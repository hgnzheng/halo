"""Stable expert routing and weighted reduction for contiguous local tokens."""

from typing import NamedTuple

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.cuda_nvrtc.runtime import load_module, warmed
from halo.kernels.moe_permute import gather_reduce_rows

_THREADS = 256


class Routes(NamedTuple):
    tokens: torch.Tensor
    offsets: torch.Tensor
    inverse: torch.Tensor
    slots: torch.Tensor
    ids: torch.Tensor
    scores: torch.Tensor | None


def _grid(n):
    return (n + _THREADS - 1) // _THREADS


def _combine(module, src, inv, gates):
    rows, k = inv.shape
    n, width = src.shape
    out = src.new_empty((rows, width))
    if out.numel():
        args = (src.contiguous(), gates, inv.contiguous(), out, n, rows, k, width, int(inv.dtype == torch.long))
        module.launch("combine", rows, _THREADS, args)
    return out


def gather_rows(src, inv, gates=None):
    """Accept DeepEP's sentinel rows. Autograd is supplied by the replay function."""
    module = warmed("moe", src)
    if (
        module is not None
        and src.dtype == torch.bfloat16
        and inv.dtype in (torch.int32, torch.long)
        and (gates is None or (gates.is_contiguous() and gates.dtype == src.dtype))
    ):
        return _combine(module, src, inv, gates)
    return gather_reduce_rows(src, inv, gates)


def _native(x, ids, experts, probabilities, bias):
    selected = None
    if probabilities is not None:
        rank = probabilities + bias
        cutoff = rank.topk(6).values[:, -1:]
        idx = torch.arange(128, device=x.device)
        order = torch.where(rank > cutoff, idx, torch.where(rank == cutoff, idx + 128, 256))
        ids = order.argsort()[:, :6].contiguous()
        selected = probabilities.gather(1, ids)
    flat = ids.flatten()
    slots = flat.argsort(stable=True)
    inverse = torch.empty_like(slots).scatter_(0, slots, torch.arange(flat.numel(), device=x.device))
    counts = ids.new_zeros(experts + 1, dtype=torch.int32)
    counts.scatter_add_(0, flat + 1, torch.ones_like(flat, dtype=torch.int32))
    return Routes(
        x.index_select(0, slots // ids.size(1)),
        counts.cumsum(0, dtype=torch.int32),
        inverse.view_as(ids).int(),
        slots.int(),
        ids,
        selected,
    )


class _Route(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ids, experts, scores, bias, module, blocks):
        rows, width = x.shape
        if scores is None:
            selected = None
        else:
            ids = x.new_empty((rows, 6), dtype=torch.long)
            selected = scores.new_empty((rows, 6))
        k = ids.size(1)
        hist = ids.new_empty((blocks, _THREADS), dtype=torch.int32)
        offsets = hist.new_empty(experts + 1)
        inverse = hist.new_empty(ids.shape)
        slots = hist.new_empty(ids.numel())
        ordered = x.new_empty((rows * k, width))
        module.launch(
            "route",
            blocks,
            _THREADS,
            (
                scores,
                bias,
                ids,
                selected,
                x,
                ordered,
                hist,
                offsets,
                inverse,
                slots,
                rows,
                k,
                experts,
                width,
                width,
                rows * k,
                None,
                None,
            ),
            cooperative=True,
        )
        ctx.module = module
        ctx.has_scores = scores is not None
        ctx.save_for_backward(inverse, ids)
        ctx.mark_non_differentiable(offsets, inverse, slots, ids)
        return ordered, offsets, inverse, slots, ids, selected

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _offsets, _inv, _slots, _ids, ds):
        inverse, ids = ctx.saved_tensors
        dx = _combine(ctx.module, grad, inverse, None)
        dp = ds.new_zeros((len(ids), 128)).scatter_(1, ids, ds) if ctx.has_scores else None
        return dx, None, None, dp, None, None, None


def route_tokens(x, *, ids=None, experts=128, logits=None, bias=None):
    """Use valid local IDs [tokens,k] or Lightning logits. Return unnormalized scores in token order.

    The first and last offsets delimit all expert rows. slots maps sorted rows to flattened gate positions.
    For an expert-parallel model, global routing and local scatter belong on opposite sides of dispatch.
    """
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous() or not 1 <= experts <= 256:
        raise ValueError("Expected contiguous BF16 rows and up to 256 local experts")
    rows = len(x)
    if logits is None:
        if (
            bias is not None
            or ids is None
            or ids.ndim != 2
            or ids.size(0) != rows
            or not ids.size(1)
            or ids.dtype not in (torch.int32, torch.long)
            or ids.device != x.device
        ):
            raise ValueError("Expected integer token assignments")
        ids = ids.long().contiguous()
        scores = None
        k = ids.size(1)
        if ids.numel():
            torch._assert_async(((ids >= 0) & (ids < experts)).all(), "Expected local expert IDs")
    else:
        if (
            ids is not None
            or experts != 128
            or logits.shape != (rows, 128)
            or bias is None
            or bias.shape != (128,)
            or any(t.dtype != torch.float32 or t.device != x.device for t in (bias, logits))
        ):
            raise ValueError("Expected 128 FP32 logits and selection biases")
        scores, bias, k = logits.contiguous().sigmoid(), bias.contiguous(), 6
    if rows * k >= 2**31 - 256:
        raise ValueError("Routing slots must fit int32")
    module = load_module("moe", x.device)
    blocks = min(_grid(rows * k), module.capacity("route", _THREADS)) if module else 0
    if not blocks:
        return _native(x, ids, experts, scores, bias)
    return Routes(*_Route.apply(x, ids, experts, scores, bias, module, blocks))


def launch_scatter_grad(module, grad, y, gates, rows, slots, de, dw):
    """Assign one warp per expert row, including a partial final block."""
    args = (grad, y, gates, rows, slots, de, dw, dw.numel(), len(grad), grad.stride(0), grad.size(1), len(rows))
    module.launch("scatter_grad", _grid(len(rows) * 32), _THREADS, args)


class _Weighted(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, gates, inverse, slots, module):
        ctx.save_for_backward(y, gates, slots)
        ctx.module, ctx.k = module, inverse.size(1)
        return _combine(module, y, inverse, gates)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        y, gates, slots = ctx.saved_tensors
        rows = (slots // ctx.k).long()
        de = torch.empty_like(y)
        dw = grad.new_empty(len(slots), dtype=torch.float32)
        launch_scatter_grad(ctx.module, grad.contiguous(), y, gates, rows, slots, de, dw)
        return de, dw.index_select(0, slots).to(gates.dtype), None, None, None


def weighted_unpermute(y, weights, plan):
    """Reduce sorted BF16 outputs with BF16 weights supplied in original token and slot order."""
    if (
        y.ndim != 2
        or len(y) != plan.slots.numel()
        or weights.shape != plan.ids.shape
        or y.dtype != torch.bfloat16
        or y.device != weights.device
        or y.device != plan.slots.device
    ):
        raise ValueError("Mismatched local rows or weights")
    gates = weights.reshape(-1).index_select(0, plan.slots).bfloat16()
    module = load_module("moe", y.device)
    if module and len(y):
        return _Weighted.apply(y.contiguous(), gates, plan.inverse, plan.slots, module)
    v = y.float() * gates.float()[:, None]
    return v[plan.inverse].sum(1).bfloat16()
