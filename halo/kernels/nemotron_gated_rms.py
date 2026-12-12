"""Group RMS normalization after the SiLU gate on Lightning's FP32 scan output."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.cuda_nvrtc.runtime import warmed
from halo.kernels.nemotron_precision import bf16

_ROWS = 8
_COLUMNS = 32


@triton.jit
def _gated_rms_terms(X, Gate, stride, eps, row, col, valid, N: tl.constexpr, G: tl.constexpr):
    ix = row[:, None] * N + col[None, :]
    iz = row[:, None] * stride + col[None, :]
    x = tl.load(X + ix, valid[:, None], 0.0).to(tl.float32)
    z = tl.load(Gate + iz, valid[:, None], 0.0).to(tl.float32)
    denominator = 1.0 + tl.exp(-z)
    silu = z / denominator
    v = x * silu
    inv = tl.rsqrt(tl.sum(v * v, axis=1) / G + eps)
    return ix, x, z, denominator, silu, v, inv


@triton.jit(do_not_specialize=["rows"])
def _gated_rms_fwd(X, Gate, W, Y, rows, stride, eps, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * T + tl.arange(0, T)
    col = tl.program_id(1) * G + tl.arange(0, G)
    valid = row < rows
    ix, _, _, _, _, v, inv = _gated_rms_terms(X, Gate, stride, eps, row, col, valid, N, G)
    w = tl.load(W + col).to(tl.float32)
    tl.store(Y + ix, bf16((v * inv[:, None]) * w[None, :]), valid[:, None])


@triton.jit(do_not_specialize=["rows"])
def _gated_rms_bwd(
    X, Gate, W, DY, DX, DG, Partial, rows, stride, eps, N: tl.constexpr, G: tl.constexpr, T: tl.constexpr
):
    tile = tl.program_id(0).to(tl.int64)
    # Process two rows at a time to bound register pressure while reducing eight weight gradients.
    R: tl.constexpr = 2
    col = tl.program_id(1) * G + tl.arange(0, G)
    w = tl.load(W + col).to(tl.float32)
    partials = tl.full((R, G), 0.0, tl.float32)
    for j in tl.range(0, T, R, loop_unroll_factor=1, num_stages=1):
        row = tile * T + j + tl.arange(0, R)
        valid = row < rows
        ix, x, z, denominator, silu, v, inv = _gated_rms_terms(X, Gate, stride, eps, row, col, valid, N, G)
        dy = tl.load(DY + ix, valid[:, None], 0.0).to(tl.float32)
        gn = dy * w[None, :]
        dinv = tl.sum(gn * v, axis=1)
        coeff = -dinv * (inv * inv * inv) / G
        dv = gn * inv[:, None] + v * coeff[:, None]
        tl.store(DX + ix, dv * silu, valid[:, None])
        sig = 1.0 / denominator
        dg = (dv * x) * sig * (1.0 + z * (1.0 - sig))
        tl.store(DG + ix, bf16(dg), valid[:, None])
        partials += dy * (v * inv[:, None])
    tl.store(Partial + tile * N + col, tl.sum(partials, axis=0))


@triton.jit(do_not_specialize=["tiles"])
def _reduce_weight(Partial, DW, tiles, N: tl.constexpr, C: tl.constexpr):
    col = tl.program_id(0) * C + tl.arange(0, C)
    sums = tl.full((C, C), 0.0, tl.float32)
    for start in range(0, tiles, C):
        row = start + tl.arange(0, C)
        offsets = row[:, None].to(tl.int64) * N + col[None, :]
        sums += tl.load(Partial + offsets, row[:, None] < tiles, 0.0)
    dw = tl.sum(sums, axis=0)
    if DW.dtype.element_ty == tl.bfloat16:
        tl.store(DW + col, bf16(dw))
    else:
        tl.store(DW + col, dw)


class GatedRMSNorm(torch.autograd.Function):
    """Return the BF16 projection input, reusing the saved output during checkpoint replay."""

    @staticmethod
    def forward(ctx, x, gate, weight, eps, group, cached):
        width = x.size(-1)
        if (
            x.shape != gate.shape
            or x.device != gate.device
            or x.device != weight.device
            or x.dtype != torch.float32
            or gate.dtype != torch.bfloat16
            or weight.dtype not in (torch.float32, torch.bfloat16)
            or weight.shape != (width,)
            or gate.stride(-1) != 1
            or not x.numel()
            or group != 512
            or width % group
        ):
            raise ValueError("Expected FP32 scan, BF16 gate and one weight per channel in groups of 512")
        ctx.stride = gate.view(-1, width).stride(0)
        x = x.contiguous()
        weight = weight.contiguous()
        ctx.save_for_backward(x, gate, weight)
        ctx.eps, ctx.group = eps, group
        ctx.cuda_module = warmed("mamba", x)
        if cached is not None:
            if cached.shape != x.shape or cached.dtype != gate.dtype or cached.device != x.device:
                raise ValueError("Saved normalization must match the gate")
            return cached
        out = torch.empty_like(x, dtype=gate.dtype)
        rows = x.numel() // width
        if ctx.cuda_module is not None:
            ctx.cuda_module.launch(
                "gated_rms",
                rows * (width // group),
                256,
                (x, gate, weight, out, rows, width, ctx.stride, int(weight.dtype == torch.float32), float(eps)),
            )
            return out
        _gated_rms_fwd[(triton.cdiv(rows, _ROWS), width // group)](
            x, gate, weight, out, rows, ctx.stride, eps, width, group, _ROWS, num_warps=8
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, gate, weight = ctx.saved_tensors
        width = weight.numel()
        rows = x.numel() // width
        tiles = triton.cdiv(rows, _ROWS)
        dx = torch.empty_like(x)
        dg = torch.empty_like(x, dtype=gate.dtype)
        partial = x.new_empty((tiles, width))
        if ctx.cuda_module is not None:
            ctx.cuda_module.launch(
                "norm_grad",
                tiles * (width // ctx.group),
                256,
                (
                    x,
                    gate,
                    weight,
                    grad.contiguous(),
                    dx,
                    dg,
                    partial,
                    rows,
                    width,
                    ctx.stride,
                    int(weight.dtype == torch.float32),
                    float(ctx.eps),
                ),
            )
            return dx, dg, partial.sum(0).to(weight.dtype), None, None, None
        dw = torch.empty_like(weight)
        _gated_rms_bwd[(tiles, width // ctx.group)](
            x,
            gate,
            weight,
            grad.contiguous(),
            dx,
            dg,
            partial,
            rows,
            ctx.stride,
            ctx.eps,
            width,
            ctx.group,
            _ROWS,
            num_warps=8,
        )
        _reduce_weight[(width // _COLUMNS,)](partial, dw, tiles, width, _COLUMNS, num_warps=4)
        return dx, dg, dw, None, None, None
