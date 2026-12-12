"""Stable local routing for BF16 expert projections."""

import torch

from halo.kernels.cuda_nvrtc.runtime import aligned, module

UNIT = "moe_route_permute"


def expert_load(ids, experts, counter):
    """Count unweighted top-k selections before dispatch. Each count must be exact in FP32."""
    lib = module(UNIT, ids)
    n = ids.numel()
    if (
        lib is None
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or ids.is_neg()
        or not 0 < n <= 2**24
        or not 0 < experts <= 256
        or (counter is not None and (
            counter.dtype != torch.float32 or counter.shape != (experts,) or counter.is_neg() or not aligned(ids, counter)
        ))
    ):
        return None
    blocks = (n + 255) // 256
    hist = ids.new_empty((experts, blocks), dtype=torch.int32)
    out = ids.new_empty(experts, dtype=torch.float32) if counter is None else counter
    lib.launch("histogram", blocks, ids, hist, n, experts)
    lib.launch("add_load", (experts + 7) // 8, hist, out, blocks, experts, int(counter is None))
    if counter is not None:
        torch.autograd.graph.increment_version(counter)
    return out


def sort_slots(ids, experts, valid, message):
    lib = module(UNIT, ids)
    n, k = ids.numel(), ids.shape[1]
    if (
        lib is None
        or ids.dtype != torch.int64
        or not ids.is_contiguous()
        or not 0 < n < 2**31
        or not 0 < experts <= 32
        or not 0 < k <= 32
        or k & (k - 1)
        or not 0 <= valid <= n
    ):
        return None
    blocks = (n + 255) // 256
    hist = ids.new_empty((experts, blocks), dtype=torch.int32)
    ends, ok = hist.new_empty(experts), hist.new_empty(1)
    dest, slots = hist.new_empty(n), hist.new_empty(valid)
    tokens, sorted_ids, inv = ids.new_empty(valid), ids.new_empty(valid), torch.empty_like(ids)
    lib.launch("histogram", blocks, ids, hist, n, experts)
    lib.launch("scan", 1, hist, ends, ok, blocks, experts, valid)
    if message is None:
        # A failed startup check must leave the CUDA context usable for fallback.
        if not ok.item():
            raise RuntimeError("CUDA route scan disagrees with the input count")
    else:
        torch._assert_async(ok, message)
    lib.launch("place", blocks, ids, hist, ends, ok, dest, tokens, slots, sorted_ids, inv, n, experts, valid, k)
    return tokens, sorted_ids, ends, inv, slots, dest


def _vectors(x, index):
    lib = module(UNIT, x)
    if (
        lib is not None
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] > 0
        and x.shape[1] % 8 == 0
        and index.dtype == torch.int64
        and aligned(x, index)
        and max(len(x), index.numel(), x.shape[1]) < 2**31
    ):
        return lib
    return None


def gather_tokens(x, index, weights=None, slots=None):
    lib = _vectors(x, index)
    if lib is None or (
        weights is not None
        and (
            weights.dtype != torch.float32
            or slots.dtype != torch.int32
            or slots.numel() != len(index)
            or not aligned(x, weights, slots)
        )
    ):
        return None
    out = x.new_empty((len(index), x.shape[1]))
    routed = x.new_empty(len(index)) if weights is not None else None
    lib.launch("gather", len(index), x, index, out, x.shape[1] // 8, weights, slots, routed)
    return out, routed


def gather_rows(x, index):
    packed = gather_tokens(x, index)
    return packed[0] if packed is not None else x.index_select(0, index)


def combine(x, inverse, weights):
    lib = _vectors(x, inverse)
    if lib is None or (
        weights is not None and (weights.dtype != x.dtype or weights.numel() != len(x) or not aligned(x, weights))
    ):
        return None
    out = x.new_empty((len(inverse), x.shape[1]))
    lib.launch("combine", len(inverse), x, inverse, weights, out, x.shape[1] // 8, len(x), inverse.shape[1])
    return out


def combine_grad(dy, x, weights, index, raw):
    lib = _vectors(dy, index)
    if (
        lib is None
        or weights.dtype != dy.dtype
        or weights.numel() != len(index)
        or not aligned(dy, weights)
        or (x is not None and (x.shape != (len(index), dy.shape[1]) or x.dtype != dy.dtype or not aligned(dy, x)))
    ):
        return None
    dx = dy.new_empty((len(index), dy.shape[1]))
    dw = dy.new_empty(len(index), dtype=torch.float32) if x is not None else None
    lib.launch("combine_grad", len(index), dy, x, weights, index, dx, dw, dy.shape[1] // 8, threads=128)
    return dx, dw if raw or dw is None else dw.to(weights.dtype)
