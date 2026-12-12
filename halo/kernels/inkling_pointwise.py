"""FP32 gate interpolation and the full-trunk relative-bank clip adjoint."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _gate_mix_kernel(H, M, P, Y, DY, DH, DM, DP, n, BACKWARD: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < n
    h = tl.load(H + i, valid, other=0).to(tl.float32)
    m = tl.load(M + i, valid, other=0).to(tl.float32)
    f = libdevice.tanh(tl.load(P + i, valid, other=0).to(tl.float32))
    g = libdevice.tanh(tl.load(P + n + i, valid, other=0).to(tl.float32))
    if BACKWARD:
        dy = tl.load(DY + i, valid, other=0).to(tl.float32)
        tl.store(DH + i, dy * (1.0 - f), valid)
        tl.store(DM + i, dy * g, valid)
        tl.store(DP + i, -(dy * h) * tl.fma(-f, f, 1.0), valid)
        tl.store(DP + n + i, (dy * m) * tl.fma(-g, g, 1.0), valid)
    else:
        tl.store(Y + i, (1.0 - f) * h + g * m, valid)


def mix_forward(h, m, pair):
    h, m, pair = h.contiguous(), m.contiguous(), pair.contiguous()
    y = torch.empty_like(h, dtype=torch.float32)
    n = h.numel()
    _gate_mix_kernel[(triton.cdiv(n, 256),)](h, m, pair, y, h, h, m, pair, n, False, 256, enable_fp_fusion=False)
    return y


def mix_vjp(h, m, pair, dy):
    h, m, pair = h.contiguous(), m.contiguous(), pair.contiguous()
    n = h.numel()
    dh, dm, dp = torch.empty_like(h), torch.empty_like(m), torch.empty_like(pair)
    _gate_mix_kernel[(triton.cdiv(n, 256),)](
        h, m, pair, dh, dy.contiguous(), dh, dm, dp, n, True, 256, enable_fp_fusion=False
    )
    return dh, dm, dp


@triton.jit
def _clip_row(
    X,
    W,
    Y,
    DY,
    D: tl.constexpr,
    H: tl.constexpr,
    LIMIT: tl.constexpr,
    SCALED: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    off = row * D + c
    x = tl.load(X + off, c < D, other=0).to(tl.float32)
    if SCALED:
        w = tl.load(W + (row % H) * D + c, c < D, other=0).to(tl.float32)
        x = x * w
    norm = tl.sqrt_rn(tl.sum(x * x, 0))
    inv = tl.div_rn(1.0, norm + 1.0e-6)
    ratio = LIMIT * inv
    factor = tl.minimum(1.0, ratio)
    if BACKWARD:
        dy = tl.load(DY + off, c < D, other=0).to(tl.float32)
        dr = tl.where(ratio <= 1.0, tl.sum(dy * x, 0), 0.0)
        dn = -(dr * LIMIT) * (inv * inv)
        y = dy * factor + dn * tl.div_rn(x, tl.where(norm == 0.0, 1.0, norm))
        if SCALED:
            y = y * w
    else:
        y = x * factor
    tl.store(Y + off, y, c < D)


def _clip(x, scale, limit, dy):
    x = x.contiguous()
    d = x.shape[-1]
    y = torch.empty_like(x)
    h = 1 if scale is None else scale.shape[0]
    _clip_row[(x.numel() // d,)](
        x,
        x if scale is None else scale,
        y,
        x if dy is None else dy.contiguous(),
        d,
        h,
        limit,
        scale is not None,
        dy is not None,
        triton.next_power_of_2(d),
        enable_fp_fusion=False,
    )
    return y


@triton.jit
def _gate_separate(
    H,
    M,
    F,
    G,
    DY,
    OUT,
    DH,
    DM,
    DF,
    DG,
    N,
    D: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    MS: tl.constexpr,
    MC: tl.constexpr,
    BACKWARD: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    valid = i < N
    h = tl.load(H + (i // D) * HS + (i % D) * HC, valid, 0).to(tl.float32)
    m = tl.load(M + (i // D) * MS + (i % D) * MC, valid, 0).to(tl.float32)
    f = libdevice.tanh(tl.load(F + i, valid, 0).to(tl.float32))
    g = libdevice.tanh(tl.load(G + i, valid, 0).to(tl.float32))
    if BACKWARD:
        dy = tl.load(DY + i, valid, 0).to(tl.float32)
        tl.store(DH + i, dy * (1.0 - f), valid)
        tl.store(DM + i, dy * g, valid)
        tl.store(DF + i, -(dy * h) * tl.fma(-f, f, 1.0), valid)
        tl.store(DG + i, (dy * m) * tl.fma(-g, g, 1.0), valid)
    else:
        tl.store(OUT + i, (1.0 - f) * h + g * m, valid)


class MessageGateMix(torch.autograd.Function):
    """Accept the two projection outputs directly, without a stacked FP32 gate tensor."""

    @staticmethod
    def forward(ctx, h, m, forget, gain):
        d = h.shape[-1]
        h, m = h.reshape(-1, d), m.reshape(-1, d)
        forget, gain = forget.contiguous(), gain.contiguous()
        y = torch.empty(forget.shape, dtype=torch.float32, device=h.device)
        _gate_separate[(triton.cdiv(h.numel(), 256),)](
            h,
            m,
            forget,
            gain,
            y,
            y,
            y,
            y,
            y,
            y,
            h.numel(),
            d,
            *h.stride(),
            *m.stride(),
            False,
            256,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(h, m, forget, gain)
        return y

    @staticmethod
    def backward(ctx, dy):
        h, m, forget, gain = ctx.saved_tensors
        dh, dm, df, dg = (torch.empty(dy.shape, device=dy.device, dtype=t.dtype) for t in (h, m, forget, gain))
        _gate_separate[(triton.cdiv(h.numel(), 256),)](
            h,
            m,
            forget,
            gain,
            dy.contiguous(),
            dh,
            dh,
            dm,
            df,
            dg,
            h.numel(),
            h.shape[-1],
            *h.stride(),
            *m.stride(),
            True,
            256,
            enable_fp_fusion=False,
        )
        return dh, dm, df, dg
