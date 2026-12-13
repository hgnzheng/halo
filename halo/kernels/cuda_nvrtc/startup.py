"""Check local CUDA arithmetic on disposable tensors before publishing either module."""

import logging
from functools import cache

import torch

from halo.env import cuda_nvrtc_enabled
from halo.kernels.cuda_nvrtc import adamw, experts, runtime
from halo.runtime.device_caps import BF16_TARGETS

logger = logging.getLogger(__name__)


def _check(result, expected):
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def _verify_experts(device):
    # Missing slots, two valid experts and one empty expert. No random draws during warmup.
    ids = torch.tensor([[2, 0], [0, -1], [2, 0]], device="cpu")
    x = torch.arange(48, device="cpu").reshape(3, 16).bfloat16()
    weights = torch.full(ids.shape, 0.5, dtype=torch.float32, device=device)
    y, idx, gates, groups, ends, inv, dest = experts.permute(x.to(device), ids.to(device), weights, 3, (3, 0, 2))
    tokens = torch.tensor([0, 1, 2, 0, 2], device="cpu")
    _check(idx, tokens)
    _check(groups, torch.tensor([0, 0, 0, 2, 2], device="cpu"))
    _check(ends, torch.tensor([3, 3, 5], dtype=torch.int32, device="cpu"))
    _check(inv, torch.tensor([[0, 3], [1, 5], [2, 4]], device="cpu"))
    _check(dest, torch.tensor([3, 0, 1, 5, 4, 2], dtype=torch.int32, device="cpu"))
    _check(y, x[tokens])
    _check(gates, torch.full_like(gates, 0.5, device="cpu"))
    expected = x.clone()
    expected[1] *= 0.5
    _check(experts.combine(y, inv, gates), expected)
    dx, dw = experts.scatter(torch.ones_like(y[:3]), y, gates, idx)
    _check(dx, torch.full_like(dx, 0.5, device="cpu"))
    _check(dw, x[tokens].float().sum(1).to(gates.dtype))

    a = (x[0:1] % 7 - 3).float()
    out = torch.empty_like(y[:1])
    gate = a.to(device=device, dtype=out.dtype)
    up = torch.ones_like(gate)
    if not experts.glu(gate, up, out):
        raise RuntimeError("GeGLU declined the startup check")
    _check(out, torch.nn.functional.gelu(a, approximate="tanh").bfloat16())

    unit = torch.ones_like(gate)
    weight = unit.flatten()
    scalar = weight[:1]
    args = (unit, None, unit, None, None, weight, scalar, out, None, None, None, None, None, 1, 16, 0, 1e-6)
    experts.warmed("experts", unit).launch("residual", 1, 256, args)
    _check(out, torch.full_like(unit, 2, device="cpu"))

    # Two rows in one block exercise both initialization and accumulation.
    pair = unit.repeat(2, 1)
    dy = torch.tensor([1, -1], device="cpu", dtype=unit.dtype).repeat(2, 8)
    da, db, dr = (torch.empty_like(pair) for _ in range(3))
    partial = torch.full((3, 16), float("nan"), dtype=torch.float32, device=device)
    args = (pair, pair, None, weight, weight, weight, scalar, None, dy.to(device), da, db, dr, partial, 2, 16, 0, 0.0)
    experts.warmed("experts", unit).launch("residual", 1, 256, args)
    _check(dr, dy)
    _check(da, dy / 2)
    _check(db, dy / 2)
    _check(partial, torch.stack((2 * dy[0], dy[0], dy[0])).float())


def _verify_adam(device, module):
    # Binary fractions give exact answers even with stochastic BF16 rounding.
    p = torch.ones(1027, dtype=torch.float32, device=device)
    q = torch.ones(15, dtype=torch.bfloat16, device=device)
    updates = [
        adamw.AdamTensor(t, torch.full_like(t, g), torch.zeros_like(t), torch.zeros_like(t), seed=7)
        for t, g in ((p, 2), (q, -2))
    ]
    norm_sq = adamw.bucket_norm_sq([u.grad for u in updates])
    _check(norm_sq, torch.tensor(4168.0, dtype=torch.float32, device="cpu"))
    hparams = adamw._coefficients(1, 0.125, (0.5, 0.75), 1e-8, 0.25)
    for skip in (False, True):
        if not adamw.step_with_scale_(module, updates, hparams, None, torch.tensor(skip, device=device), 1):
            raise RuntimeError("AdamW declined the startup check")
        for u, sign in zip(updates, (1, -1), strict=True):
            _check(u.param, torch.full_like(u.param, 0.96875 - sign * 0.125, device="cpu"))
            _check(u.exp_avg, torch.full_like(u.param, sign, device="cpu"))
            _check(u.exp_avg_sq, torch.ones_like(u.param, device="cpu"))


@torch.no_grad()
def verify(name, device, module):
    if name == "experts":
        _verify_experts(device)
    else:
        _verify_adam(device, module)


_UNITS = (
    ("experts", ("route", "combine", "scatter_grad", "glu", "residual"), "route"),
    ("adamw", ("clip_adamw", "scaled_adamw"), "clip_adamw"),
)


@cache
def _warm(device, agree=None):
    candidates = {}
    try:
        supported = (
            cuda_nvrtc_enabled()
            and (device.type != "cuda" or (device.index is not None and torch.cuda.is_available()))
            and torch.cuda.get_device_capability(device) in BF16_TARGETS
        )
    except (RuntimeError, OSError) as exc:
        logger.warning("Cannot query CUDA capability on %s (%s)", device, exc)
        supported = False
    if supported:
        for name, entries, cooperative in _UNITS:
            try:
                module = runtime.load_module(name, device)
                if module is None:
                    continue
                for entry in entries:
                    module.function(entry)
                if not module.capacity(cooperative, 256):
                    raise RuntimeError("Cooperative launch unavailable")
                runtime.check_module(name, device, module, verify)
                candidates[name] = module
            except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError, AssertionError) as exc:
                logger.warning("Keeping native operations for %s on %s (%s)", name, device, exc)
    names = tuple(name for name, _, _ in _UNITS)
    local = [int(name in candidates) for name in names]
    agreed = local if agree is None else agree(local)
    for name, enabled in zip(names, agreed, strict=True):
        if enabled:
            runtime.publish(name, device, candidates[name])
        else:
            runtime.unpublish(name, device)
            if name in candidates:
                logger.warning("Keeping native operations for %s on %s (declined by a peer rank)", name, device)


def warm_experts(device, agree=None):
    """Collectively admit each module once, even if a peer cannot probe its device."""
    device = torch.device(device)
    if device.type != "cuda":
        return
    if device.index is None:
        try:
            if torch.cuda.is_available():
                device = torch.device("cuda", torch.cuda.current_device())
        except (RuntimeError, OSError) as exc:
            logger.warning("Cannot resolve the current CUDA device (%s)", exc)
    _warm(device, agree)
