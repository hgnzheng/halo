"""Packed Lightning projection to contiguous SSD inputs and its first-order adjoint."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from halo.kernels.nemotron_precision import INTERPRET, bf16, fp32

_TILE = 16
_BLOCK = 64


@triton.jit
def _softplus(raw):
    e = tl.exp(tl.minimum(raw, 20.0))
    if INTERPRET:
        # The interpreter lacks libdevice. Recover the rounding error in 1 + e.
        u = 1.0 + e
        log = tl.log(u) + (e - (u - 1.0)) / u
    else:
        log = libdevice.log1p(e)
    return fp32(bf16(tl.where(raw > 20.0, raw, log)))


@triton.jit
def _tap(P, ids, row, t, c, valid, J: tl.constexpr):
    valid = valid & (t >= J)
    if ids is not None:
        left = tl.load(ids + row - J, valid, 0)
        right = tl.load(ids + row, valid, 0)
        valid = valid & (left == right)
    x = tl.load(P + (row[:, None] - J) * 10304 + 4096 + c[None, :], valid[:, None], 0)
    return fp32(x), valid


@triton.jit
def _plane(X, B, C, part, row, c):
    if part < 4096:
        ptr = X + row[:, None] * 4096 + c[None, :]
    elif part < 5120:
        ptr = B + row[:, None] * 1024 + (c[None, :] - 4096)
    else:
        ptr = C + row[:, None] * 1024 + (c[None, :] - 5120)
    return ptr


@triton.jit(do_not_specialize=["length"])
def _projection(
    P,
    W,
    Bias,
    DTBias,
    Ids,
    X,
    B,
    C,
    Delta,
    DG,
    DP,
    Partials,
    length,
    LO: tl.constexpr,
    HI: tl.constexpr,
    BACKWARD: tl.constexpr,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch, tile = tl.program_id(2), tl.program_id(1)
    part = tl.program_id(0) * BLOCK
    # The last three lanes reconstruct future SiLU derivatives for this tile's input gradient.
    step: tl.constexpr = T - 3 if BACKWARD else T
    lane = tl.arange(0, T)
    t = tile * step + lane
    row = batch.to(tl.int64) * length + t
    keep = t < length
    own = keep & (lane < step)
    if BACKWARD:
        offset = (batch.to(tl.int64) * tl.num_programs(1) + tile) * 30784
    if part == 6144:
        h = tl.arange(0, 64)
        dt_addr = row[:, None] * 10304 + 10240 + h[None, :]
        dt = fp32(tl.load(P + dt_addr, own[:, None], 0))
        dt_bias = bf16(fp32(tl.load(DTBias + h)))
        raw = fp32(bf16(dt + fp32(dt_bias)[None, :]))
        smooth = _softplus(raw)
        dt_ptr = Delta + row[:, None] * 64 + h[None, :]
        if BACKWARD:
            dt_dy = fp32(bf16(tl.load(dt_ptr, own[:, None], 0)))
            e = tl.exp(tl.minimum(raw, 20.0))
            dt_dx = tl.where(raw > 20.0, dt_dy, dt_dy * e / (1.0 + e))
            grad = bf16(tl.where((smooth >= LO) & (smooth <= HI), dt_dx, 0.0))
            tl.store(DP + dt_addr, grad, own[:, None])
            tl.store(Partials + offset + 30720 + h, tl.sum(fp32(grad), 0))
        else:
            tl.store(dt_ptr, tl.clamp(smooth, LO, HI), own[:, None])
    else:
        c = part + tl.arange(0, BLOCK)
        ptr = _plane(X, B, C, part, row, c)
        acc = fp32(tl.load(Bias + c))[None, :] + tl.full((T, BLOCK), 0, tl.float32)
        valid = keep
        for j in tl.static_range(4):
            x, valid = _tap(P, Ids, row, t, c, valid, j)
            w = fp32(tl.load(W + c * 4 + (3 - j)))
            acc += x * w[None, :]
        if BACKWARD:
            sig = tl.sigmoid(acc)
            dy = fp32(tl.load(ptr, keep[:, None], 0))
            da = dy * sig * (1.0 + acc * (1.0 - sig))
            dest = Partials + offset + c
            tl.store(dest + 24576, tl.sum(tl.where(own[:, None], da, 0.0), 0))
            dx = tl.full((T, BLOCK), 0, tl.float32)
            valid = keep
            for j in tl.static_range(4):
                x, valid = _tap(P, Ids, row, t, c, valid, j)
                w = fp32(tl.load(W + c * 4 + (3 - j)))
                dw = tl.sum(tl.where(own[:, None], da * x, 0.0), 0)
                tl.store(dest + (3 - j) * 6144, dw)
                index = (lane[:, None] + j) % T + tl.full((T, BLOCK), 0, tl.int32)
                future = tl.gather(tl.where(valid[:, None], da, 0.0), index, axis=0)
                dx += future * w[None, :]
            tl.store(DP + row[:, None] * 10304 + 4096 + c[None, :], bf16(dx), own[:, None])
            if part < 4096:
                dg = tl.load(DG + row[:, None] * 4096 + c[None, :], own[:, None], 0)
                tl.store(DP + row[:, None] * 10304 + c[None, :], dg, own[:, None])
        else:
            tl.store(ptr, bf16(acc / (1.0 + tl.exp(-acc))), keep[:, None])


@triton.jit(do_not_specialize=["tiles"])
def _reduce(Partials, DW, DB, DTime, tiles, R: tl.constexpr):
    start = tl.program_id(0) * 64
    i = start + tl.arange(0, 64)
    acc = tl.full((R, 64), 0, tl.float32)
    for first in range(0, tiles, R):
        r = first + tl.arange(0, R)
        acc += tl.load(Partials + r[:, None].to(tl.int64) * 30784 + i[None, :], r[:, None] < tiles, 0)
    g = tl.sum(acc, 0)
    if start < 24576:
        tl.store(DW + (i % 6144) * 4 + i // 6144, bf16(g))
    elif start < 30720:
        tl.store(DB + (i - 24576), bf16(g))
    else:
        tl.store(DTime + (i - 30720), fp32(bf16(g)) if DTime.dtype.element_ty == tl.float32 else bf16(g))


@lru_cache(maxsize=16)
def _limits(limits):
    # torch.clamp converts scalar limits to the dtype of the BF16 operand.
    lo, hi = torch.tensor(limits, device="cpu", dtype=torch.bfloat16).tolist()
    if not lo <= hi:
        raise ValueError("Invalid time step interval")
    return lo, hi


class PackedConv(torch.autograd.Function):
    """Return a gate view, X, B, C and the FP32 scan step. Each contiguous run of IDs is a document."""

    @staticmethod
    def forward(ctx, projected, weight, bias, dt_bias, ids, limits):
        if projected.ndim != 3 or projected.shape[-1] != 10304 or not projected.numel():
            raise ValueError("Expected a nonempty Lightning projection [batch, length, 10304]")
        batch, length = projected.shape[:2]
        if weight.shape != (6144, 4) or bias.shape != (6144,) or dt_bias.shape != (64,):
            raise ValueError("Expected 6144 four-tap filters, 6144 biases and 64 time biases")
        if any(t.dtype != torch.bfloat16 for t in (projected, weight, bias)) or dt_bias.dtype not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise TypeError("Expected BF16 projection, filters and bias, and BF16 or FP32 time bias")
        if ids is not None and (ids.shape != (batch, length) or ids.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Document IDs must be int32 or int64 with shape [batch, length]")
        if any(t is not None and t.device != projected.device for t in (weight, bias, dt_bias, ids)):
            raise ValueError("All operands must share a device")
        if not projected.is_contiguous():
            raise ValueError("Expected a contiguous projection")
        weight, bias, dt_bias = weight.contiguous(), bias.contiguous(), dt_bias.contiguous()
        ids = ids.contiguous() if ids is not None else None
        x, b, c = (projected.new_empty(batch, length, n) for n in (4096, 1024, 1024))
        delta = projected.new_empty(batch, length, 64, dtype=torch.float32)
        lo, hi = _limits(tuple(limits))
        _projection[(6144 // _BLOCK + 1, triton.cdiv(length, _TILE), batch)](
            projected,
            weight,
            bias,
            dt_bias,
            ids,
            x,
            b,
            c,
            delta,
            None,
            None,
            None,
            length,
            lo,
            hi,
            False,
            _TILE,
            _BLOCK,
            num_warps=8,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(projected, weight, bias, dt_bias, ids)
        ctx.limits = lo, hi
        return projected[..., :4096], x, b, c, delta

    @staticmethod
    @once_differentiable
    def backward(ctx, dgate, dx, db, dc, ddelta):
        p, w, bias, dt_bias, ids = ctx.saved_tensors
        batch, length = p.shape[:2]
        tiles = triton.cdiv(length, _TILE - 3)
        dp = torch.empty_like(p)
        partials = p.new_empty(batch * tiles, 30784, dtype=torch.float32)
        _projection[(6144 // _BLOCK + 1, tiles, batch)](
            p,
            w,
            bias,
            dt_bias,
            ids,
            dx.contiguous(),
            db.contiguous(),
            dc.contiguous(),
            ddelta.contiguous(),
            dgate.contiguous(),
            dp,
            partials,
            length,
            *ctx.limits,
            True,
            _TILE,
            _BLOCK,
            num_warps=8,
            enable_fp_fusion=False,
        )
        dw, dbias, dtime = torch.empty_like(w), torch.empty_like(bias), torch.empty_like(dt_bias)
        _reduce[(30784 // 64,)](partials, dw, dbias, dtime, batch * tiles, 32)
        return dp, dw, dbias, dtime, None, None
