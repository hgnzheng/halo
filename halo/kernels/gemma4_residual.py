"""Gemma decoder residuals and optional per-layer input gate."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import tanh

from halo.kernels.cuda_nvrtc.runtime import warmed
from halo.kernels.gemma4_tiled_ce import linear_backward
from halo.kernels.lowp.gemma4_dense import start_dense_backward


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rms(x, eps, H: tl.constexpr):
    inv = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
    return x * inv, inv


@triton.jit
def _rms_grad(dy, weight, unit, inv, H: tl.constexpr):
    g = dy * weight
    return (g - unit * (tl.sum(g * unit, 0) / H)) * inv


@triton.jit(do_not_specialize=["rows"])
def _residual(
    A,
    B,
    R,
    Wa,
    Wb,
    W,
    Scalar,
    Out,
    Grad,
    Da,
    Db,
    Dr,
    Partial,
    rows,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    PAIR: tl.constexpr,
    BACK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    valid = i < H
    pid = tl.program_id(0)
    scalar = tl.load(Scalar).to(tl.float32)
    dwa = tl.zeros((BLOCK,), tl.float32)
    dwb = tl.zeros((BLOCK,), tl.float32)
    # Reload weights at use so the paired backward can keep the same four-warp reduction.
    for r in tl.range(pid, rows, tl.num_programs(0), disable_licm=BACK, num_stages=1):
        off = r * H + i
        a = tl.load(A + off, valid, 0.0).to(tl.float32)
        if PAIR:
            b = tl.load(B + off, valid, 0.0).to(tl.float32)
            ua, ia = _rms(a, eps, H)
            ub, ib = _rms(b, eps, H)
            wa = tl.load(Wa + i, valid, 0.0).to(tl.float32)
            wb = tl.load(Wb + i, valid, 0.0).to(tl.float32)
            a = _bf16(_bf16(ua * wa) + _bf16(ub * wb))
        u, inv = _rms(a, eps, H)
        w = tl.load(W + i, valid, 0.0).to(tl.float32)
        if BACK:
            dy = _bf16(tl.load(Grad + off, valid, 0.0).to(tl.float32) * scalar)
            tl.store(Dr + off, dy, valid)
            # Each program owns one FP32 partial. Only later rows read its previous contribution.
            base = Partial + pid * H + i
            dw = tl.load(base, valid & (r != pid), 0.0)
            tl.store(base, dw + dy * u, valid)
            dx = _rms_grad(dy, w, u, inv, H)
            if PAIR:
                g = _bf16(dx)
                dwa += g * ua
                dwb += g * ub
                wa = tl.load(Wa + i, valid, 0.0, volatile=True).to(tl.float32)
                dx = _rms_grad(g, wa, ua, ia, H)
                wb = tl.load(Wb + i, valid, 0.0, volatile=True).to(tl.float32)
                tl.store(Db + off, _rms_grad(g, wb, ub, ib, H), valid)
            tl.store(Da + off, dx, valid)
        else:
            residual = tl.load(R + off, valid, 0.0).to(tl.float32)
            tl.store(Out + off, _bf16(residual + _bf16(u * w)) * scalar, valid)
    if BACK and PAIR:
        base = Partial + pid * H + i
        step = tl.num_programs(0) * H
        tl.store(base + step, dwa, valid)
        tl.store(base + 2 * step, dwb, valid)


class GemmaResidual(torch.autograd.Function):
    """One or two feed-forward branches. Recompute their normalization in registers for backward."""

    @staticmethod
    def forward(ctx, a, b, residual, wa, wb, w, scalar, eps, pool=None, overlap=False):
        ctx.overlap = overlap
        ctx.pool = pool if b is not None and getattr(pool, "branch_backward", False) else None
        a = a.contiguous()
        b = b.contiguous() if b is not None else None
        out = torch.empty_like(a)
        rows = a.numel() // w.numel()
        ctx.save_for_backward(a, b, wa, wb, w, scalar)
        ctx.params = (rows, eps, w.numel(), triton.next_power_of_2(w.numel()), b is not None)
        ctx.module = warmed("experts", a)
        width = w.numel()
        if (
            ctx.module is not None
            and rows
            and width <= 4096
            and width % 4 == 0
            and scalar.numel() == 1
            and scalar.dtype in (torch.bfloat16, torch.float32)
            and all(
                t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 8 == 0
                for t in (a, b, residual, wa, wb, w)
                if t is not None
            )
        ):
            ctx.shape = (rows, width, int(scalar.dtype == torch.float32), float(eps))
            ctx.module.launch(
                "residual",
                rows,
                256,
                (a, b, residual, wa, wb, w, scalar, out, None, None, None, None, None, *ctx.shape),
            )
            return out
        ctx.module = None
        _residual[(rows,)](
            a, b, residual.contiguous(), wa, wb, w, scalar, out, None, None, None, None, None, *ctx.params, False
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b, wa, wb, w, scalar = ctx.saved_tensors
        run = _backward_segment(ctx.params, ctx.module, getattr(ctx, "shape", None))
        inputs = a, b, wa, wb, w, scalar, grad.contiguous()
        grads = run(*inputs) if ctx.pool is None else ctx.pool.run(run, *inputs)
        if ctx.overlap:
            start_dense_backward(a, grads[0])
        return *grads, None, None, *([None] * (len(ctx.needs_input_grad) - 8))


@cache
def _backward_segment(params, module, shape):
    # Bind the selected implementation and geometry. All tensor addresses,
    # including refreshed FSDP weights, are supplied anew by the caller.
    def run(a, b, wa, wb, w, scalar, grad):
        programs = min(params[0], 1024)
        partial = a.new_empty((3 if b is not None else 1, programs, w.numel()), dtype=torch.float32)
        da, dr = torch.empty_like(a), torch.empty_like(a)
        db = torch.empty_like(b) if b is not None else None
        if module is not None:
            grad = grad.contiguous()
            if grad.data_ptr() % 8:
                grad = grad.clone()
            module.launch(
                "residual",
                programs,
                256,
                (a, b, None, wa, wb, w, scalar, None, grad, da, db, dr, partial, *shape),
            )
        else:
            _residual[(programs,)](
                a, b, None, wa, wb, w, scalar, None, grad.contiguous(), da, db, dr, partial, *params, True
            )
        dw, *branches = partial.sum(1).to(w.dtype).unbind()
        dwa, dwb = branches if b is not None else (None, None)
        return da, db, dr, dwa, dwb, dw

    return run


@triton.jit(do_not_specialize=["rows"])
def _gate(
    X,
    Gate,
    Emb,
    Out,
    Grad,
    Dg,
    De,
    rows,
    H: tl.constexpr,
    P: tl.constexpr,
    BACK: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    g = tl.zeros((M, N), tl.float32)
    for start in range(0, H, K):
        k = start + tl.arange(0, K)
        a = tl.load(X + i[:, None] * H + k[None, :], (i[:, None] < rows) & (k[None, :] < H), 0.0)
        w = tl.load(Gate + j[:, None] * H + k[None, :], (j[:, None] < P) & (k[None, :] < H), 0.0)
        g = tl.dot(a, tl.trans(w), g)
    off = i[:, None] * P + j[None, :]
    mask = (i[:, None] < rows) & (j[None, :] < P)
    emb = tl.load(Emb + off, mask, 0.0).to(tl.float32)
    x = _bf16(g)
    t = tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))
    act = _bf16(0.5 * x * (1.0 + t))
    if BACK:
        dy = tl.load(Grad + off, mask, 0.0).to(tl.float32)
        slope = 0.5 * (1.0 + t + x * (1.0 - t * t) * 0.7978845608028654 * (1.0 + 0.134145 * x * x))
        tl.store(Dg + off, _bf16(dy * emb) * slope, mask)
        tl.store(De + off, dy * act, mask)
    else:
        tl.store(Out + off, act * emb, mask)


class GemmaInputGate(torch.autograd.Function):
    """Fuse the gate GEMM with tanh-GELU and the per-layer embedding multiply."""

    @staticmethod
    def forward(ctx, x, gate, emb):
        x, emb = x.contiguous(), emb.contiguous()
        p, h = gate.shape
        rows = x.numel() // h
        ctx.params = (rows, h, p)
        ctx.grid = (triton.cdiv(rows, 64), triton.cdiv(p, 64))
        ctx.save_for_backward(x, gate, emb)
        y = torch.empty_like(emb)
        _gate[ctx.grid](x, gate, emb, y, None, None, None, *ctx.params, False, 64, 64, 64)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, gate, emb = ctx.saved_tensors
        dg, de = torch.empty_like(emb), torch.empty_like(emb)
        _gate[ctx.grid](x, gate, emb, None, grad.contiguous(), dg, de, *ctx.params, True, 64, 64, 64)
        rows, h, p = ctx.params
        dx = x.new_zeros((rows, h), dtype=torch.float32)
        dw = torch.empty_like(gate)
        linear_backward(dg.view(rows, p), x.view(rows, h), gate, dx, dw)
        dx = dx.to(x.dtype)
        return dx.view_as(x), dw, de


@cache
def warm_residual(device, h, p, pair, dtype, eps, scalar_dtype):
    """Warm the two directions outside any checkpoint's saved-tensor hooks."""
    with (
        torch.inference_mode(False),
        torch.enable_grad(),
        torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
    ):
        a = torch.zeros((2, h), device=device, dtype=dtype, requires_grad=True)
        w = a.new_ones(h)
        scalar = a.new_ones(1, dtype=scalar_dtype)
        for dual in {pair, False} if p else {pair}:
            weight = w if dual else None
            out = GemmaResidual.apply(a, a if dual else None, a, weight, weight, w, scalar, eps)
            torch.autograd.grad(out.sum(), a)
        if p:
            gate = GemmaInputGate.apply(a, a.new_zeros((p, h)), a.new_zeros((2, p)))
            torch.autograd.grad(gate.sum(), a)
