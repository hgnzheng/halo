"""Small Hopper kernels for the fully checkpointed Mini trunk."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels.inkling_pointwise import _gate_separate


@triton.jit
def _head_clip(
    X,
    W,
    Scale,
    DY,
    Y,
    ROWS,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    STRIDE_B: tl.constexpr,
    STRIDE_S: tl.constexpr,
    LIMIT: tl.constexpr,
    WEIGHT: tl.constexpr,
    LOG: tl.constexpr,
    BACK: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    cols = tl.arange(0, C)
    offset = rows[:, None] * D + cols[None, :]
    valid = (rows[:, None] < ROWS) & (cols[None, :] < D)
    x = tl.load(X + offset, valid, 0).to(tl.float32)
    if WEIGHT:
        w = tl.load(W + (rows % H)[:, None] * D + cols[None, :], cols[None, :] < D, 0).to(tl.float32)
        x = x * w
    norm = tl.sqrt_rn(tl.sum(x * x, axis=1))
    inv = tl.div_rn(1.0, norm + 1.0e-6)
    ratio = LIMIT * inv
    clip = tl.minimum(ratio, 1.0)
    if LOG:
        token = rows // H
        tau = tl.load(Scale + (token // S) * STRIDE_B + (token % S) * STRIDE_S, rows < ROWS, 0)
    if BACK:
        dy = tl.load(DY + offset, valid, 0).to(tl.float32)
        if LOG:
            dy = (dy * tau[:, None]).to(X.dtype.element_ty).to(tl.float32)
        dr = tl.where(ratio <= 1.0, tl.sum(dy * x, axis=1), 0.0)
        dn = -(dr * LIMIT) * (inv * inv)
        out = dy * clip[:, None] + dn[:, None] * tl.div_rn(x, tl.where(norm == 0.0, 1.0, norm)[:, None])
        if WEIGHT:
            out = out * w
    else:
        out = x * clip[:, None]
        if LOG:
            out = out.to(X.dtype.element_ty).to(tl.float32) * tau[:, None]
    tl.store(Y + offset, out, valid)


def _clip_rows(x, weight, scale, limit, dy):
    batch, seq, heads, width = x.shape
    x = x.contiguous()
    rows = batch * seq * heads
    out = torch.empty_like(x)
    ps = (0, 0) if scale is None else scale.expand(batch, seq).stride()
    _head_clip[(triton.cdiv(rows, 8),)](
        x,
        x if weight is None else weight,
        x if scale is None else scale,
        x if dy is None else dy.contiguous(),
        out,
        rows,
        seq,
        heads,
        width,
        *ps,
        limit,
        weight is not None,
        scale is not None,
        dy is not None,
        8,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return out


class HeadClip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, limit):
        ctx.save_for_backward(x, weight, scale)
        ctx.limit = limit
        return _clip_rows(x, weight, scale, ctx.limit, None)

    @staticmethod
    def backward(ctx, dy):
        return _clip_rows(*ctx.saved_tensors, ctx.limit, dy), None, None, None


@triton.jit
def _output_gate(X, Z, DY, Y, DZ, SIZE, BACK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    keep = i < SIZE
    x = tl.load(X + i, keep, 0).to(tl.float32)
    gate = tl.sigmoid(tl.load(Z + i, keep, 0).to(tl.float32))
    if BACK:
        dy = tl.load(DY + i, keep, 0).to(tl.float32)
        tl.store(Y + i, dy * gate, keep)
        tl.store(DZ + i, ((dy * x) * (1.0 - gate)) * gate, keep)
    else:
        tl.store(Y + i, x * gate, keep)


class OutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, z):
        x, z = x.contiguous(), z.contiguous()
        out = torch.empty_like(x)
        _output_gate[(triton.cdiv(x.numel(), 512),)](x, z, x, out, z, x.numel(), False, 512)
        ctx.save_for_backward(x, z)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, z = ctx.saved_tensors
        dx, dz = torch.empty_like(x), torch.empty_like(z)
        _output_gate[(triton.cdiv(x.numel(), 512),)](x, z, dy.contiguous(), dx, dz, x.numel(), True, 512)
        return dx, dz


@triton.jit
def _gate_pair(
    Z,
    WF,
    WG,
    H,
    M,
    Y,
    F,
    G,
    ROWS,
    D: tl.constexpr,
    K: tl.constexpr,
    HS: tl.constexpr,
    HC: tl.constexpr,
    MS: tl.constexpr,
    MC: tl.constexpr,
    SAVE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MIX: tl.constexpr = True,
):
    r = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, K)
    z = tl.load(Z + r[:, None] * K + k[None, :], r[:, None] < ROWS, 0)
    wf = tl.load(WF + c[:, None] * K + k[None, :], c[:, None] < D, 0)
    wg = tl.load(WG + c[:, None] * K + k[None, :], c[:, None] < D, 0)
    f = tl.dot(z, tl.trans(wf), input_precision="ieee").to(z.dtype)
    g = tl.dot(z, tl.trans(wg), input_precision="ieee").to(z.dtype)
    offset = r[:, None] * D + c[None, :]
    valid = (r[:, None] < ROWS) & (c[None, :] < D)
    if SAVE:
        tl.store(F + offset, f, valid)
        tl.store(G + offset, g, valid)
    if not MIX:
        return
    h = tl.load(H + r[:, None] * HS + c[None, :] * HC, valid, 0).to(tl.float32)
    m = tl.load(M + r[:, None] * MS + c[None, :] * MC, valid, 0).to(tl.float32)
    f = libdevice.tanh(f.to(tl.float32))
    g = libdevice.tanh(g.to(tl.float32))
    tl.store(Y + offset, (1.0 - f) * h + g * m, valid)


class GatePair(torch.autograd.Function):
    """Frozen rank-64 forget and gain projections with their FP32 message interpolation."""

    @staticmethod
    def forward(ctx, h, m, z, wf, wg, save):
        width, rank = wf.shape
        rows = h.numel() // width
        hidden, message = h.reshape(rows, width), m.reshape(rows, width)
        out = torch.empty(h.shape, dtype=torch.float32, device=h.device)
        f, g = (z.new_empty(h.shape), z.new_empty(h.shape)) if save else (out, out)
        _gate_pair[(triton.cdiv(rows, 16), triton.cdiv(width, 64))](
            z.contiguous(),
            wf,
            wg,
            hidden,
            message,
            out,
            f,
            g,
            rows,
            width,
            rank,
            *hidden.stride(),
            *message.stride(),
            save,
            16,
            64,
            enable_fp_fusion=False,
        )
        if save:
            ctx.save_for_backward(hidden, message, f, g, wf, wg)
        return out

    @staticmethod
    def backward(ctx, dy):
        h, m, f, g, wf, wg = ctx.saved_tensors
        dh, dm = (torch.empty(dy.shape, device=dy.device, dtype=t.dtype) for t in (h, m))
        df, dg = torch.empty_like(f), torch.empty_like(g)
        _gate_separate[(triton.cdiv(h.numel(), 256),)](
            h,
            m,
            f,
            g,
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
        # The W6 cast edges round each projection's input adjoint to BF16 first.
        dz = df @ wf + dg @ wg
        return dh, dm, dz, None, None, None


@triton.jit
def _small_rms(
    X, DY, OUT, ROWS, D: tl.constexpr, EPS: tl.constexpr, BACK: tl.constexpr, R: tl.constexpr, C: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    valid = (row[:, None] < ROWS) & (c[None, :] < D)
    off = row[:, None] * D + c[None, :]
    x = tl.load(X + off, valid, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    z = x * inv[:, None]
    if BACK:
        dy = tl.load(DY + off, valid, 0).to(tl.float32)
        z = inv[:, None] * (dy - z * (tl.sum(dy * z, 1) / D)[:, None])
    tl.store(OUT + off, z, valid)


def _small_rms_rows(x, eps, dy):
    rows, width = x.numel() // x.shape[-1], x.shape[-1]
    out = torch.empty_like(x)
    _small_rms[(triton.cdiv(rows, 8),)](
        x,
        x if dy is None else dy.contiguous(),
        out,
        rows,
        width,
        eps,
        dy is not None,
        8,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return out


class SmallRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps):
        x = x.contiguous()
        ctx.save_for_backward(x)
        ctx.eps = eps
        return _small_rms_rows(x, eps, None)

    @staticmethod
    def backward(ctx, dy):
        return _small_rms_rows(ctx.saved_tensors[0], ctx.eps, dy), None
