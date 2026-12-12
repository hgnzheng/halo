"""Frozen four-tap depthwise causal convolution, residual and scaling."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _conv4(
    X,
    W,
    Mask,
    Position,
    Y,
    S: tl.constexpr,
    D: tl.constexpr,
    XB: tl.constexpr,
    XT: tl.constexpr,
    XC: tl.constexpr,
    MASKED: tl.constexpr,
    PACKED: tl.constexpr,
    DX: tl.constexpr,
    INV_DIVISOR: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0).to(tl.int64) * T + tl.arange(0, T)
    c = tl.program_id(1) * C + tl.arange(0, C)
    offset = (b * S + t[:, None]) * D + c[None, :]
    valid = (t[:, None] < S) & (c[None, :] < D)
    xbase = b.to(tl.int64) * XB + c[None, :].to(tl.int64) * XC
    own = tl.load(X + xbase + t[:, None].to(tl.int64) * XT, valid, other=0).to(tl.float32)
    acc = tl.full((T, C), 0.0, tl.float32)
    for tap in tl.static_range(4):
        src = t + (tap if DX else tap - 3)
        src_valid = (src >= 0) & (src < S)
        if PACKED:
            # lag cannot exceed the destination's distance from its document start.
            dest = src if DX else t
            position = tl.load(Position + dest, (dest >= 0) & (dest < S), other=0)
            src_valid = src_valid & (position >= (tap if DX else 3 - tap))
        if (DX and tap == 0) or (not DX and tap == 3):
            x = own
            if PACKED:
                x = tl.where(src_valid[:, None], x, 0.0)
        else:
            x = tl.load(X + xbase + src[:, None].to(tl.int64) * XT, src_valid[:, None] & (c[None, :] < D), other=0).to(
                tl.float32
            )
        if DX:
            x = x * INV_DIVISOR
        elif MASKED:
            x = x * tl.load(Mask + b * S + src, src_valid, other=0).to(tl.float32)[:, None]
        weight = tl.load(W + c * 4 + (3 - tap if DX else tap), c < D, other=0).to(tl.float32)
        acc = tl.fma(x, weight[None, :], acc)
    if DX:
        if MASKED:
            acc = acc * tl.load(Mask + b * S + t, t < S, other=0).to(tl.float32)[:, None]
        y = acc + own * INV_DIVISOR
    else:
        y = (acc + own) * INV_DIVISOR
    tl.store(Y + offset, y, valid)


def _apply_conv(x, w, mask, positions, dx):
    b, s, d = x.shape
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    _conv4[(triton.cdiv(s, 16), triton.cdiv(d, 64), b)](
        x,
        w,
        x if mask is None else mask,
        x if positions is None else positions,
        y,
        s,
        d,
        *x.stride(),
        mask is not None,
        positions is not None,
        dx,
        1 / math.sqrt(5.0),
        16,
        64,
        enable_fp_fusion=False,
    )
    return y


class FrozenConv4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mask, positions=None):
        w = w.contiguous()
        mask = None if mask is None else mask.contiguous()
        positions = None if positions is None else positions.contiguous()
        ctx.save_for_backward(w, mask, positions)
        return _apply_conv(x, w, mask, positions, False)

    @staticmethod
    def backward(ctx, dy):
        w, mask, positions = ctx.saved_tensors
        dx = _apply_conv(dy, w, mask, positions, True)
        return (dx,) + (None,) * (len(ctx.needs_input_grad) - 1)
