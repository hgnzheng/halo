"""Row RMS and the two independently normalized inputs of a Mini message gate."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_rows(
    X,
    M,
    W,
    Y,
    Inv,
    DY,
    DX,
    DM,
    DW,
    D: tl.constexpr,
    XS: tl.constexpr,
    XC: tl.constexpr,
    MS: tl.constexpr,
    MC: tl.constexpr,
    EPS: tl.constexpr,
    PAIR: tl.constexpr,
    WEIGHT: tl.constexpr,
    BACKWARD: tl.constexpr,
    NEED_DW: tl.constexpr,
    WIDTH: tl.constexpr,
    DYR: tl.constexpr = 0,
    DYC: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    side = tl.program_id(1)
    c = tl.arange(0, WIDTH)
    if PAIR and side == 1:
        x = tl.load(M + row * MS + c * MC, c < D, 0).to(tl.float32)
    else:
        x = tl.load(X + row * XS + c * XC, c < D, 0).to(tl.float32)
    offset = (row * (2 if PAIR else 1) + side) * D + c
    stat = row * (2 if PAIR else 1) + side
    if WEIGHT:
        w = tl.load(W + c, c < D, 0).to(tl.float32)
    if BACKWARD:
        r = tl.load(Inv + stat)
        z = x * r
        dy = tl.load(DY + row * DYR + (side * D + c) * DYC, c < D, 0).to(tl.float32)
        if NEED_DW:
            tl.store(DW + row * D + c, z * dy, c < D)
        if WEIGHT:
            dy = dy * w
        dx = r * (dy - z * (tl.sum(dy * z, 0) / D))
        if PAIR and side == 1:
            tl.store(DM + row * D + c, dx, c < D)
        else:
            tl.store(DX + row * D + c, dx, c < D)
    else:
        r = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        y = x * r
        if WEIGHT:
            y = y * w
        tl.store(Y + offset, y, c < D)
        tl.store(Inv + stat, r)


class InklingRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, message, weight, eps, dtype):
        # Batched readers leave a stride of 48D between adjacent tokens.
        d = x.shape[-1]
        rows = x.numel() // d
        pair = message is not None
        hidden = x.reshape(rows, d)
        other = message.reshape(rows, d) if pair else hidden
        inv = torch.empty((rows, 2 if pair else 1), device=x.device, dtype=torch.float32)
        out = torch.empty((*x.shape[:-1], d * (2 if pair else 1)), device=x.device, dtype=dtype)
        _rms_rows[(rows, 2 if pair else 1)](
            hidden,
            other,
            weight if weight is not None else x,
            out,
            inv,
            out,
            out,
            out,
            out,
            d,
            *hidden.stride(),
            *other.stride(),
            eps,
            pair,
            weight is not None,
            False,
            False,
            triton.next_power_of_2(d),
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(hidden, other if pair else None, weight, inv)
        ctx.shape = x.shape
        return out

    @staticmethod
    def backward(ctx, dy):
        x, m, w, inv = ctx.saved_tensors
        rows, d = x.shape
        pair = m is not None
        dw_needed = ctx.needs_input_grad[2]
        dx = torch.empty(ctx.shape, device=x.device, dtype=x.dtype)
        dm = torch.empty(ctx.shape, device=x.device, dtype=m.dtype) if pair else dx
        dw = torch.empty((rows, d), device=x.device, dtype=torch.float32) if dw_needed else dx
        grad = dy.reshape(rows, -1)
        other = m if pair else x
        _rms_rows[(rows, 2 if pair else 1)](
            x,
            other,
            w if w is not None else x,
            dx,
            inv,
            grad,
            dx,
            dm,
            dw,
            d,
            *x.stride(),
            *other.stride(),
            0.0,
            pair,
            w is not None,
            True,
            dw_needed,
            triton.next_power_of_2(d),
            *grad.stride(),
            enable_fp_fusion=False,
        )
        return dx, dm if pair else None, dw.sum(0).to(w.dtype) if dw_needed else None, None, None
