"""One cooperative CUDA launch for a complete gradient set or one ordinary launch after a distributed norm."""

import ctypes
import functools
import math
from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor

from halo.kernels.cuda_nvrtc.runtime import load_module, warmed

_THREADS = 256
_TILE = 4 * _THREADS


class AdamTensor(NamedTuple):
    """Moments follow the parameter dtype. For BF16, pass the optimizer's per-name, per-step Philox seed."""

    param: Tensor
    grad: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor
    seed: int | None = None
    decay: bool = True
    expert: bool = False


def _descriptors(updates: Sequence[AdamTensor], *scalars: Tensor | None) -> tuple[list[list[int]], int]:
    """Pack addresses as 64-bit words. Validate every read and write before the launch can change any state."""
    device = updates[0].param.device
    rows, intervals = [], []
    tiles = 0
    for p, grad, m, v, seed, decay, expert in updates:
        if p.dtype != m.dtype or p.dtype != v.dtype:
            raise ValueError("AdamW moments must match the parameter dtype")
        if p.dtype == torch.bfloat16 and (type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("BF16 AdamW requires a uint32 seed for each parameter")
        if type(decay) is not bool:
            raise TypeError("decay must be a Python boolean")
        pointers = []
        for tensor in (p, grad, m, v):
            if (
                type(tensor) not in (Tensor, torch.nn.Parameter)
                or tensor.device != device
                or tensor.dtype not in (torch.float32, torch.bfloat16)
                or tensor.shape != p.shape
                or tensor.layout != torch.strided
                or not tensor.is_contiguous()
                or tensor.is_neg()
            ):
                raise ValueError("AdamW expects contiguous local BF16 or FP32 tensors of matching shape on one device")
            address = tensor.data_ptr()
            if address % tensor.element_size():
                raise ValueError("unaligned AdamW storage")
            pointers.append(address)
            if tensor.numel():
                intervals.append((address, address + tensor.nbytes))
        if p.numel():
            flags = (
                int(p.dtype == torch.bfloat16)
                | (int(grad.dtype == torch.bfloat16) << 1)
                | (int(decay) << 2)
                | (int(expert) << 3)
            )
            rows.append([*pointers, p.numel(), tiles, flags, seed if p.dtype == torch.bfloat16 else 0])
            tiles += (p.numel() + _TILE - 1) // _TILE
    for scalar in scalars:
        if scalar is not None:
            intervals.append((scalar.data_ptr(), scalar.data_ptr() + scalar.nbytes))
    intervals.sort()
    if any(prev[1] > cur[0] for prev, cur in zip(intervals, intervals[1:], strict=False)):
        raise ValueError("overlapping AdamW tensors")
    return rows, tiles


def _coefficients(
    step: int, lr: float, betas: tuple[float, float], eps: float, weight_decay: float
) -> tuple[float, ...]:
    b1, b2 = betas
    if (
        type(step) is not int
        or step < 1
        or not all(type(x) in (float, int) and math.isfinite(x) for x in (b1, b2, lr, eps, weight_decay))
        or not 0 <= b1 < 1
        or not 0 <= b2 < 1
        or eps <= 0
        or lr < 0
        or weight_decay < 0
    ):
        raise ValueError("invalid AdamW step or hyperparameters")
    # Round 1 - beta only after subtraction, just as the eager optimizer does.
    return (b1, b2, 1.0 - b1, 1.0 - b2, lr / (1 - b1**step), math.sqrt(1 - b2**step), eps, 1 - lr * weight_decay)


@torch.no_grad()
def try_clip_adamw_(
    updates: Sequence[AdamTensor],
    *,
    step: int,
    lr: float,
    max_norm: float,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    global_norm: Tensor | None = None,
    skip: Tensor | None = None,
) -> Tensor | None:
    """Return the pre-clip norm on device, or None without writes when the fast path is unavailable.

    Supply all local gradients in one call. With sharded gradients the caller must first reduce the norm across
    ranks and pass it as a separate FP32 scalar. Otherwise the kernel computes the norm over these tensors only.
    A nonpositive limit disables clipping. The gradients stay intact. A nonfinite norm or true skip flag suppresses
    all parameter and moment stores. The caller owns step counters, RNG seeds and any wrapper version counters.
    """
    if not updates or not updates[0].param.is_cuda:
        return None
    device = updates[0].param.device
    for scalar, dtype in ((global_norm, torch.float32), (skip, torch.bool)):
        if scalar is not None and (
            type(scalar) is not Tensor
            or scalar.device != device
            or scalar.layout != torch.strided
            or scalar.dtype != dtype
            or scalar.numel() != 1
            or scalar.is_neg()
        ):
            raise ValueError(f"expected a device scalar of type {dtype}")
    if type(max_norm) not in (int, float) or math.isnan(max_norm):
        raise ValueError("max_norm must be a Python number")
    hparams = _coefficients(step, lr, betas, eps, weight_decay)
    rows, tiles = _descriptors(updates, global_norm, skip)
    if not tiles:
        return None
    with torch.cuda.device(device):
        module = load_module("adamw", device)
        if module is None:
            return None
        return _launch(module, updates, rows, tiles, hparams, global_norm, skip, max_norm)


def bucket_norm_sq(shards):
    """One resident grid computes the local FP32 sum for one reduction group. No parameter writes."""
    module = warmed("adamw", shards[0])
    if module is None:
        return None
    device = shards[0].device
    rows, tiles = [], 0
    for g in shards:
        if (
            type(g) is not Tensor
            or g.device != device
            or g.dtype not in (torch.float32, torch.bfloat16)
            or not g.is_contiguous()
            or g.is_neg()
        ):
            return None
        if g.numel():
            rows.append([0, g.data_ptr(), 0, 0, g.numel(), tiles, 2 * int(g.dtype == torch.bfloat16), 0])
            tiles += (g.numel() + _TILE - 1) // _TILE
    if not tiles:
        return None
    return _launch(module, shards, rows, tiles, (0.0,) * 8, None, None, 0.0, norm_only=True)


def _scaled_rows(updates, scale, skip):
    device = updates[0].param.device
    if any(
        t is not None
        and (type(t) is not Tensor or t.device != device or t.dtype != dt or t.numel() != 1 or t.is_neg())
        for t, dt in ((scale, torch.float32), (skip, torch.bool))
    ):
        return None
    try:
        rows, tiles = _descriptors(updates, scale, skip)
    except ValueError:
        return None
    return (rows, tiles) if tiles else None


def step_with_scale_(module, updates, hparams, scale, skip, divisor):
    """Consume the trainer's globally reduced clip coefficient. Never infer it from local shards."""
    table = _scaled_rows(updates, scale, skip)
    if table is None:
        return False
    rows, tiles = table
    return (
        _launch(module, updates, rows, tiles, hparams, None, skip, 0.0, deferred=True, scale=scale, divisor=divisor)
        is not None
    )


def unit_launches(module, units, hparams, scale, skip, divisor):
    """Validate ``units`` (lists of updates) as one set, as :func:`step_with_scale_` would, and return one
    ``(index, launch)`` per nonempty unit over its slice of the same descriptor table, or None where the single launch
    would decline. The mode-1 update is pointwise per tile and draws noise per parameter, so slicing changes no value."""
    table = _scaled_rows([u for unit in units for u in unit], scale, skip)
    if table is None:
        return None
    rows, start, launches = table[0], 0, []
    for index, unit in enumerate(units):
        part = [list(row) for row in rows[start : start + sum(1 for u in unit if u.param.numel())]]
        if not part:
            continue
        start += len(part)
        first = part[0][5]
        for row in part:
            row[5] -= first
        tiles = sum((row[4] + _TILE - 1) // _TILE for row in part)
        launch = functools.partial(
            _launch, module, unit, part, tiles, hparams, None, skip, 0.0, deferred=True, scale=scale, divisor=divisor
        )
        launches.append((index, launch))
    return launches


def _launch(
    module,
    updates,
    rows,
    tiles,
    hparams,
    global_norm,
    skip,
    max_norm,
    *,
    deferred=False,
    scale=None,
    divisor=1,
    norm_only=False,
):
    device = updates[0].device if norm_only else updates[0].param.device
    with torch.cuda.device(device):
        cooperative = global_norm is None and not deferred
        blocks = min(tiles, module.capacity("clip_adamw", _THREADS)) if cooperative else min(tiles, 2**31 - 1)
        if not blocks:
            return None
        table = torch.tensor(rows, dtype=torch.int64, device="cpu", pin_memory=True).to(device, non_blocking=True)
        partial = torch.empty(blocks if cooperative else 0, dtype=torch.float32, device=device)
        norm = torch.empty((), dtype=torch.float32, device=device)
        args = (
            table,
            len(rows),
            ctypes.c_uint64(tiles),
            partial,
            norm,
            global_norm,
            skip,
            float(max_norm),
            *map(float, hparams),
            scale,
            1.0 / divisor,
            2 if norm_only else int(deferred),
        )
        module.launch("clip_adamw", blocks, _THREADS, args, cooperative=cooperative)
    if norm_only:
        return norm
    # CUDA driver stores bypass ATen. Invalidate every cached reader, including on a device-side skip.
    torch.autograd.graph.increment_version([t for u in updates for t in (u.param, u.exp_avg, u.exp_avg_sq)])
    return norm


def check_optimizer(module):
    """Exercise the cooperative reduction and both parameter formats without touching training state."""
    if not module.capacity("clip_adamw", _THREADS):
        return False
    updates = []
    for n, dtype in ((1025, torch.bfloat16), (3, torch.float32)):
        p = torch.ones(n, device=module.device, dtype=dtype)
        updates.append(AdamTensor(p, p * 0.5, torch.zeros_like(p), torch.zeros_like(p), 0))
    params = _coefficients(1, 0.125, (0.5, 0.75), 1.0e-8, 0.0)
    rows, tiles = _descriptors(updates)
    norm = _launch(module, updates, rows, tiles, params, None, None, 0.0)
    ok = (norm - math.sqrt(257)).abs() < 1.0e-5
    for update in updates:
        ok &= (update.param == 0.875).all() & (update.exp_avg == 0.25).all() & (update.exp_avg_sq == 0.0625).all()
    return bool(ok)
