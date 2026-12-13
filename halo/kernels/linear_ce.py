"""Chunked BF16 vocabulary projection with cross-entropy, accuracy and entropy."""

import torch
import triton
import triton.language as tl

from halo.kernels.bf16 import round_bf16
from halo.kernels.fp32_matmul import mm_fp32
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_CHUNK = 2048
_STAT_BLOCK = 4096
_GRAD_TILE = 4096


@triton.jit
def _tile_stats(Z, MAX, SUM, MOMENT, BEST, V: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    part = tl.program_id(1)
    c = part * BLOCK + tl.arange(0, BLOCK)
    mask = c < V
    value = tl.load(Z + r * V + c, mask, other=-float("inf")).to(tl.float32)
    peak = tl.max(value, 0)
    best = tl.min(tl.where(value == peak, c, V), 0)
    delta = value - peak
    p = tl.where(mask, tl.exp(delta), 0.0)
    slot = r * tl.cdiv(V, BLOCK) + part
    tl.store(MAX + slot, peak)
    tl.store(SUM + slot, tl.sum(p, 0))
    tl.store(MOMENT + slot, tl.sum(p * tl.where(mask, delta, 0.0), 0))
    tl.store(BEST + slot, best)


@triton.jit
def _normalizer(
    Z,
    TARGET,
    MAX,
    SUM,
    MOMENT,
    BEST,
    SHIFT,
    LOGSUM,
    LOSS,
    HIT,
    ENTROPY,
    V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    IGNORE: tl.constexpr,
):
    r = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    offset = r * TILES + tile
    local = tl.load(MAX + offset, tile < TILES, other=-float("inf"))
    peak = tl.max(local, 0)
    best = tl.load(BEST + offset, tile < TILES, other=V)
    top = tl.min(tl.where(local == peak, best, V), 0)
    delta = tl.where(tile < TILES, local - peak, 0.0)
    mass = tl.load(SUM + offset, tile < TILES, other=0.0)
    moment = tl.load(MOMENT + offset, tile < TILES, other=0.0)
    scale = tl.exp(delta)
    total = tl.sum(scale * mass, 0)
    logsum = tl.log(total)
    entropy = logsum - tl.sum(scale * (moment + delta * mass), 0) / total
    target = tl.load(TARGET + r)
    valid = target != IGNORE
    label = tl.load(Z + r * V + tl.where((target >= 0) & (target < V), target, 0)).to(tl.float32)
    tl.store(SHIFT + r, peak)
    tl.store(LOGSUM + r, logsum)
    tl.store(LOSS + r, tl.where(valid, (peak - label) + logsum, 0.0))
    tl.store(HIT + r, (top == target) & valid)
    tl.store(ENTROPY + r, tl.where(valid, entropy, 0.0))


@triton.jit
def _logit_grad(Z, TARGET, SHIFT, LOGSUM, V: tl.constexpr, BLOCK: tl.constexpr, IGNORE: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    target = tl.load(TARGET + r)
    z = tl.load(Z + r * V + c, c < V, other=0.0).to(tl.float32)
    p = tl.exp((z - tl.load(SHIFT + r)) - tl.load(LOGSUM + r))
    dz = tl.where(target == IGNORE, 0.0, p - (c == target).to(tl.float32))
    tl.store(Z + r * V + c, round_bf16(dz), c < V)


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, labels, chunk):
        n = len(x)
        v, _ = weight.shape
        tiles = triton.cdiv(v, _STAT_BLOCK)
        capacity = min(chunk, n)
        z = x.new_empty((capacity, v))
        maxima, sums, moments = x.new_empty((3, capacity, tiles), dtype=torch.float32).unbind()
        best = x.new_empty((capacity, tiles), dtype=torch.int32)
        shift, logsum = x.new_empty((2, capacity), dtype=torch.float32).unbind()
        loss, entropy = x.new_empty((2, n), dtype=torch.float32).unbind()
        hits = x.new_empty(n, dtype=torch.int32)
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = last = dz = None
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            rows = x[start:stop]
            target = labels[start:stop]
            size = len(rows)
            z_chunk = z[:size]
            torch.mm(rows, weight.T, out=z_chunk)
            _tile_stats[(size, tiles)](z_chunk, maxima, sums, moments, best, v, _STAT_BLOCK)
            _normalizer[(size,)](
                z_chunk,
                target,
                maxima,
                sums,
                moments,
                best,
                shift,
                logsum,
                loss[start:],
                hits[start:],
                entropy[start:],
                v,
                tiles,
                triton.next_power_of_2(tiles),
                LABEL_IGNORE_INDEX,
            )
            if dx is None and not ctx.needs_input_grad[1]:
                continue
            _logit_grad[(size, triton.cdiv(v, _GRAD_TILE))](
                z_chunk,
                target,
                shift,
                logsum,
                v,
                _GRAD_TILE,
                LABEL_IGNORE_INDEX,
            )
            if dx is not None:
                torch.mm(z_chunk, weight, out=dx[start:stop])
            if ctx.needs_input_grad[1]:
                # Defer a single product. For multiple chunks, finish the FP32 accumulation
                # before saving it so backward can run twice without changing a saved tensor.
                if stop == n and dw is None:
                    last, dz = rows, z_chunk
                else:
                    dw = mm_fp32(z_chunk.T, rows, out=dw)
        ctx.save_for_backward(dx, dw, last, dz)
        ctx.weight_shape = weight.shape
        correct, ent = hits.sum(), entropy.sum()
        ctx.mark_non_differentiable(correct, ent)
        return loss.sum(), correct, ent

    @staticmethod
    def backward(ctx, scale, _hits, _entropy):
        dx, partial, rows, dz = ctx.saved_tensors
        dw = None
        if ctx.needs_input_grad[1]:
            if partial is not None:
                dw = (partial * scale).to(torch.bfloat16)
            elif rows is None:
                dw = scale.new_zeros(ctx.weight_shape, dtype=torch.bfloat16)
            else:
                dw = (mm_fp32(dz.T, rows) * scale).to(torch.bfloat16)
        return None if dx is None else dx * scale, dw, None, None


def linear_ce_sum(x, weight, labels, *, chunk=_CHUNK):
    """Sum of token losses, number correct and entropy sum. Inputs are unshifted matrix rows and aligned targets."""
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1] or labels.shape != (len(x),):
        raise ValueError("Expected [tokens, hidden], [vocabulary, hidden] and [tokens]")
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or labels.dtype != torch.long:
        raise TypeError("Expected BF16 hidden states and weight and int64 labels")
    if not (x.device == weight.device == labels.device) or not 0 < chunk <= _CHUNK:
        raise ValueError("Use one device and a positive chunk size up to 2048")
    v, h = weight.shape
    if not v or not h or max(v * h, chunk * v, chunk * h) >= 2**31:
        raise ValueError("Expected positive dimensions with 32-bit tile offsets")
    torch._assert_async(((labels == LABEL_IGNORE_INDEX) | ((labels >= 0) & (labels < v))).all(), "Invalid target")
    return _LinearCE.apply(x.contiguous(), weight.contiguous(), labels.contiguous(), chunk)


def warm_linear_ce(v, h):
    """Load all chunk variants without allocating a vocabulary matrix."""
    b, f, i, long = torch.bfloat16, torch.float32, torch.int32, torch.long
    tiles = triton.cdiv(v, _STAT_BLOCK)
    variants = [
        (_tile_stats, (b, f, f, f, i, v, _STAT_BLOCK)),
        (
            _normalizer,
            (b, long, f, f, f, i, f, f, f, i, f, v, tiles, triton.next_power_of_2(tiles), LABEL_IGNORE_INDEX),
        ),
        (_logit_grad, (b, long, f, f, v, _GRAD_TILE, LABEL_IGNORE_INDEX)),
    ]
    for kernel, args in variants:
        _ = kernel.warmup(*args, grid=(1,)).run
