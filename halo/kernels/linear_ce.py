"""Chunked BF16 vocabulary projection with cross-entropy, accuracy and entropy."""

import torch
import triton
import triton.language as tl

from halo.kernels.bf16 import bf16_dot, round_bf16
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_CHUNK = 2048
_ROWS = 64
_VOCAB = 128
_HIDDEN = 64
_GRAD_TILE = 4096


@triton.jit(do_not_specialize=["n"])
def _project(
    X,
    W,
    Z,
    MAX,
    SUM,
    MOMENT,
    BEST,
    n,
    H: tl.constexpr,
    V: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    # Keep all token tiles for one vocabulary tile adjacent to reuse W in L2.
    r = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.program_id(1) * N + tl.arange(0, N)
    acc = tl.full((M, N), 0.0, tl.float32)
    for i in range(tl.cdiv(H, K)):
        h = i * K + tl.arange(0, K)
        x = tl.load(X + r[:, None] * H + h[None, :], (r[:, None] < n) & (h[None, :] < H), other=0)
        w = tl.load(W + c[:, None] * H + h[None, :], (c[:, None] < V) & (h[None, :] < H), other=0)
        acc = bf16_dot(x, tl.trans(w), acc)
    # Match the projection's storage precision before computing any statistics.
    z = round_bf16(acc)
    tl.store(Z + r[:, None] * V + c[None, :], z, (r[:, None] < n) & (c[None, :] < V))
    value = tl.where(c[None, :] < V, z.to(tl.float32), -float("inf"))
    peak = tl.max(value, 1)
    best = tl.min(tl.where(value == peak[:, None], c[None, :], V), 1)
    delta = value - peak[:, None]
    p = tl.exp(delta)
    slot = r * tl.cdiv(V, N) + tl.program_id(1)
    tl.store(MAX + slot, peak, r < n)
    tl.store(SUM + slot, tl.sum(p, 1), r < n)
    tl.store(MOMENT + slot, tl.sum(p * tl.where(c[None, :] < V, delta, 0.0), 1), r < n)
    tl.store(BEST + slot, best, r < n)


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


@triton.jit(do_not_specialize=["n"])
def _weight_grad(
    DZ, X, PREV, OUT, SCALE, n, H: tl.constexpr, V: tl.constexpr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr
):
    c = tl.program_id(0) * N + tl.arange(0, N)
    h = tl.program_id(1) * K + tl.arange(0, K)
    acc = tl.full((N, K), 0.0, tl.float32)
    for i in range(tl.cdiv(n, M)):
        r = i * M + tl.arange(0, M)
        dz = tl.load(DZ + r[:, None] * V + c[None, :], (r[:, None] < n) & (c[None, :] < V), other=0)
        x = tl.load(X + r[:, None] * H + h[None, :], (r[:, None] < n) & (h[None, :] < H), other=0)
        acc = bf16_dot(tl.trans(dz), x, acc)
    offsets = c[:, None] * H + h[None, :]
    mask = (c[:, None] < V) & (h[None, :] < H)
    if PREV is not None:
        acc += tl.load(PREV + offsets, mask, other=0.0)
    if SCALE is None:
        tl.store(OUT + offsets, acc, mask)
    else:
        tl.store(OUT + offsets, round_bf16(acc * tl.load(SCALE)), mask)


def _accumulate(dz, x, prev, out, scale=None):
    v, h = out.shape
    _weight_grad[(triton.cdiv(v, _VOCAB), triton.cdiv(h, _HIDDEN))](
        dz,
        x,
        prev,
        out,
        scale,
        len(x),
        h,
        v,
        _ROWS,
        _VOCAB,
        _HIDDEN,
    )


class _LinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, labels, chunk):
        n = len(x)
        v, h = weight.shape
        tiles = triton.cdiv(v, _VOCAB)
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
            _project[(triton.cdiv(size, _ROWS), tiles)](
                rows,
                weight,
                z,
                maxima,
                sums,
                moments,
                best,
                size,
                h,
                v,
                _ROWS,
                _VOCAB,
                _HIDDEN,
            )
            _normalizer[(size,)](
                z,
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
                z,
                target,
                shift,
                logsum,
                v,
                _GRAD_TILE,
                LABEL_IGNORE_INDEX,
            )
            if dx is not None:
                torch.mm(z[:size], weight, out=dx[start:stop])
            if ctx.needs_input_grad[1]:
                # Defer the final product until the upstream scale is known.
                if stop == n:
                    last, dz = rows, z[:size]
                else:
                    prev = dw
                    if dw is None:
                        dw = torch.empty_like(weight, dtype=torch.float32)
                    _accumulate(z, rows, prev, dw)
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
            dw = scale.new_empty(ctx.weight_shape, dtype=torch.bfloat16)
            if rows is None:
                dw.zero_()
            else:
                _accumulate(dz, rows, partial, dw, scale)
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
    tiles = triton.cdiv(v, _VOCAB)
    variants = [
        (_project, (b, b, b, f, f, f, i, _CHUNK, h, v, _ROWS, _VOCAB, _HIDDEN)),
        (
            _normalizer,
            (b, long, f, f, f, i, f, f, f, i, f, v, tiles, triton.next_power_of_2(tiles), LABEL_IGNORE_INDEX),
        ),
        (_logit_grad, (b, long, f, f, v, _GRAD_TILE, LABEL_IGNORE_INDEX)),
    ]
    for prev in (None, f):
        for out, scale in ((f, None), (b, f)):
            variants.append((_weight_grad, (b, b, prev, out, scale, _CHUNK, h, v, _ROWS, _VOCAB, _HIDDEN)))
    for kernel, args in variants:
        _ = kernel.warmup(*args, grid=(1,)).run
