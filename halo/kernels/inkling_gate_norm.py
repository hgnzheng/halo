"""Combine the Mini gate's residual interpolation and its single consuming RMSNorm."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels.inkling_w7 import _gate_pair


@triton.jit
def _mix_rms(
    H,
    M,
    F,
    G,
    W,
    Y,
    INV,
    DY,
    DH,
    DM,
    DF,
    DG,
    D: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    MS: tl.constexpr,
    MC: tl.constexpr,
    EPS: tl.constexpr,
    BACKWARD: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    valid = col < D
    i = row * D + col
    h = tl.load(H + row * HS + col * HC, valid, 0).to(tl.float32)
    m = tl.load(M + row * MS + col * MC, valid, 0).to(tl.float32)
    f = libdevice.tanh(tl.load(F + i, valid, 0).to(tl.float32))
    g = libdevice.tanh(tl.load(G + i, valid, 0).to(tl.float32))
    weight = tl.load(W + col, valid, 0).to(tl.float32)
    mixed = (1.0 - f) * h + g * m
    if BACKWARD:
        r = tl.load(INV + row)
        z = mixed * r
        dz = tl.load(DY + i, valid, 0).to(tl.float32) * weight
        dx = r * (dz - z * (tl.sum(dz * z, 0) / D))
        tl.store(DH + i, dx * (1.0 - f), valid)
        tl.store(DM + i, dx * g, valid)
        tl.store(DF + i, -(dx * h) * tl.fma(-f, f, 1.0), valid)
        tl.store(DG + i, (dx * m) * tl.fma(-g, g, 1.0), valid)
    else:
        r = tl.rsqrt(tl.sum(mixed * mixed, 0) / D + EPS)
        tl.store(INV + row, r)
        tl.store(Y + i, mixed * r * weight, valid)


class GatedRMS(torch.autograd.Function):
    """Keep the BF16 projection boundaries, with no materialized FP32 mixed state."""

    @staticmethod
    def forward(ctx, h, m, z, wf, wg, weight, eps):
        d = h.shape[-1]
        rows = h.numel() // d
        hidden, message = h.reshape(rows, d), m.reshape(rows, d)
        f, g = (z.new_empty(h.shape) for _ in range(2))
        out = torch.empty_like(f)
        inv = h.new_empty(rows, dtype=torch.float32)
        strides = (*hidden.stride(), *message.stride())
        _gate_pair[(triton.cdiv(rows, 16), triton.cdiv(d, 64))](
            z.contiguous(),
            wf,
            wg,
            hidden,
            message,
            out,
            f,
            g,
            rows,
            d,
            64,
            *strides,
            True,
            16,
            64,
            False,
            enable_fp_fusion=False,
        )
        _mix_rms[(rows,)](
            hidden,
            message,
            f,
            g,
            weight,
            out,
            inv,
            out,
            out,
            out,
            out,
            out,
            d,
            *strides,
            eps,
            False,
            triton.next_power_of_2(d),
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(hidden, message, f, g, wf, wg, weight, inv)
        return out

    @staticmethod
    def backward(ctx, dy):
        h, m, f, g, wf, wg, weight, inv = ctx.saved_tensors
        rows, d = h.shape
        dh, dm = h.new_empty(dy.shape), m.new_empty(dy.shape)
        df, dg = torch.empty_like(f), torch.empty_like(g)
        _mix_rms[(rows,)](
            h,
            m,
            f,
            g,
            weight,
            dy,
            inv,
            dy.contiguous(),
            dh,
            dm,
            df,
            dg,
            d,
            *h.stride(),
            *m.stride(),
            0.0,
            True,
            triton.next_power_of_2(d),
            enable_fp_fusion=False,
        )
        return dh, dm, df @ wf + dg @ wg, None, None, None, None
