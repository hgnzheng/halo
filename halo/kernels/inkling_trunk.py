"""Mini's frozen relative-bias bank and top-k weight normalization."""

import torch
import triton
import triton.language as tl

from halo.kernels import inkling_mini
from halo.kernels.inkling_pointwise import _clip


@triton.jit
def _relative(
    X,
    Scale,
    Bank,
    Out,
    S: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    LIMIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    bh = tl.program_id(2).to(tl.int64)
    b, h = bh // H, bh % H
    s = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    d = tl.arange(0, 16)
    x = tl.load(X + ((b * S + s[:, None]) * H + h) * 16 + d[None, :], s[:, None] < S, 0).to(tl.float32)
    scale = tl.load(Scale + h * 16 + d).to(tl.float32)
    x *= scale[None, :]
    norm = tl.sqrt_rn(tl.sum(x * x, 1))
    factor = tl.minimum(1.0, LIMIT * tl.div_rn(1.0, norm + 1.0e-6))
    clipped = (x * factor[:, None]).to(tl.bfloat16)
    w = tl.load(Bank + d[:, None] * R + n[None, :], n[None, :] < R, 0)
    out = tl.dot(clipped, w)
    tl.store(Out + (bh.to(tl.int64) * S + s[:, None]) * R + n[None, :], out, (s[:, None] < S) & (n[None, :] < R))


class RelativeBank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, bank, limit):
        b, s, h, _ = x.shape
        r = bank.shape[-1]
        out = x.new_empty((b, h, s, r))
        _relative[(triton.cdiv(s, 32), triton.cdiv(r, 64), b * h)](
            x.contiguous(), scale.contiguous(), bank.contiguous(), out, s, h, r, limit, 32, 64, enable_fp_fusion=False
        )
        ctx.save_for_backward(x, scale, bank)
        ctx.limit = limit
        return out

    @staticmethod
    def backward(ctx, dy):
        x, scale, bank = ctx.saved_tensors
        rows = dy.transpose(1, 2)
        if inkling_mini.options.w13_sink_backward and rows.is_contiguous():
            # Sink backward writes BSHD. Fold those rows into one GEMM and feed
            # its contiguous output directly to the clip adjoint.
            dclip = (rows.view(-1, rows.size(-1)) @ bank.T).view_as(x)
        else:
            dclip = (dy @ bank.T).transpose(1, 2)
        return _clip(x, scale, ctx.limit, dclip), None, None, None


@triton.jit
def _picked(
    Scores,
    Idx,
    Out,
    DY,
    E: tl.constexpr,
    K: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    idx = tl.load(Idx + row * K + j, j < K, 0)
    w = tl.load(Scores + row * E + idx, j < K, 0)
    denom = tl.sum(w, 0) + EPS
    p = tl.div_rn(w, denom)
    if BACKWARD:
        grad = tl.load(DY + row * K + j, j < K, 0) * SCALE
        dx = tl.div_rn(grad, denom) - tl.sum(grad * tl.div_rn(p, denom), 0)
        tl.store(Out + row * E + idx, dx, j < K)
    else:
        tl.store(Out + row * K + j, p * SCALE, j < K)


class NormalizePicked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, ids, scale, eps):
        rows, k = ids.shape
        scores, ids = scores.contiguous(), ids.contiguous()
        weights = scores.new_empty((rows, k))
        _picked[(rows,)](
            scores,
            ids,
            weights,
            weights,
            scores.size(1),
            k,
            scale,
            eps,
            False,
            triton.next_power_of_2(k),
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(scores, ids)
        ctx.scale, ctx.eps = scale, eps
        return weights

    @staticmethod
    def backward(ctx, grad):
        scores, ids = ctx.saved_tensors
        rows, k = ids.shape
        dx = torch.zeros_like(scores)
        # Native topk returns distinct IDs in each row, so every store is unique.
        _picked[(rows,)](
            scores,
            ids,
            dx,
            grad.contiguous(),
            scores.size(1),
            k,
            ctx.scale,
            ctx.eps,
            True,
            triton.next_power_of_2(k),
            enable_fp_fusion=False,
        )
        return dx, None, None, None


@triton.jit
def _lora_add(
    Base,
    Low,
    Weight,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, 16)
    low = tl.load(Low + rows[:, None] * 16 + rk[None, :], rows[:, None] < M, 0)
    w = tl.load(Weight + cols[:, None] * 16 + rk[None, :], cols[:, None] < N, 0)
    offs = rows[:, None].to(tl.int64) * N + cols[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    base = tl.load(Base + rows[:, None].to(tl.int64) * STRIDE + cols[None, :], valid, 0)
    # PEFT rounds the B projection, scales it, then adds to the base projection.
    projected = tl.dot(low, tl.trans(w)).to(tl.bfloat16).to(tl.float32)
    delta = (projected * SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(Out + offs, base.to(tl.float32) + delta, valid)


class LoraAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, low, weight, scale):
        n = weight.size(0)
        m = base.numel() // n
        out = torch.empty_like(base, memory_format=torch.contiguous_format)
        base = base.reshape(m, n)
        if base.stride(1) != 1:
            base = base.contiguous()
        _lora_add[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
            base,
            low.contiguous(),
            weight.contiguous(),
            out,
            m,
            n,
            base.stride(0),
            scale,
            32,
            64,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(low, weight)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad):
        low, weight = ctx.saved_tensors
        dz = (grad * ctx.scale).reshape(-1, weight.size(0))
        return grad, (dz @ weight).view_as(low), dz.T @ low.reshape(-1, 16), None
