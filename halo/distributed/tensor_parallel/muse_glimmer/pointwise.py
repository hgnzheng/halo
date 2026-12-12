"""Muse elementwise kernels. Explicit BF16 products retain the eager rounding points."""

import torch
import triton
import triton.language as tl

from halo.distributed.tensor_parallel.muse_glimmer.projections import (
    down_projector,
    fp8_forward,
    input_gradient,
    paired_columns,
)
from halo.distributed.tensor_parallel.muse_glimmer.row_parallel import row_sum
from halo.kernels.cuda_nvrtc.activation import rotate_qk, swiglu


@triton.jit
def round_bf16(x):
    # Round ties to even, including at the boundaries between exponents. Keeping the
    # rounded significand explicit also prevents a fused multiply-add across this cast.
    bits = x.to(tl.uint32, bitcast=True)
    hi = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    hi = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, hi)
    return hi.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _rotate(
    X,
    C,
    S,
    Y,
    H: tl.constexpr,
    N,
    D: tl.constexpr,
    xb,
    xh,
    xs,
    cb,
    cs,
    sb,
    ss,
    BACK: tl.constexpr,
    SCALE: tl.constexpr,
):
    token = tl.program_id(0)
    b, t, h = token // N, token % N, tl.program_id(1)
    d = tl.arange(0, D)
    other = (d + D // 2) % D
    base = b * xb + h * xh + t * xs
    x = tl.load(X + base + d).to(tl.float32)
    pair = tl.load(X + base + other).to(tl.float32)
    if not BACK and SCALE != 1.0:
        x = round_bf16(x * SCALE).to(tl.float32)
        pair = round_bf16(pair * SCALE).to(tl.float32)
    c = tl.load(C + b * cb + t * cs + d).to(tl.float32)
    if BACK:
        s = tl.load(S + b * sb + t * ss + other).to(tl.float32)
        pair = tl.where(d < D // 2, pair, -pair)
    else:
        s = tl.load(S + b * sb + t * ss + d).to(tl.float32)
        pair = tl.where(d < D // 2, -pair, pair)
    a = round_bf16(x * c).to(tl.float32)
    z = round_bf16(pair * s).to(tl.float32)
    y = round_bf16(a + z)
    if BACK and SCALE != 1.0:
        y = round_bf16(y.to(tl.float32) * SCALE)
    tl.store(Y + ((b * H + h) * N + t) * D + d, y)


def rotate(x, c, s, back, scale=1.0):
    if x.stride(-1) != 1:
        x = x.contiguous()
    b, h, n, d = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _rotate[(b * n, h)](
        x,
        c,
        s,
        out,
        h,
        n,
        d,
        *x.stride()[:3],
        c.stride(0) if c.shape[0] > 1 else 0,
        c.stride(1),
        s.stride(0) if s.shape[0] > 1 else 0,
        s.stride(1),
        back,
        scale,
        enable_fp_fusion=False,
    )
    return out


class Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, c, s, scale=1.0):
        ctx.scale = scale
        ctx.save_for_backward(c, s)
        if (pair := rotate_qk(q, k, c, s, scale, False)) is not None:
            return pair
        return rotate(q, c, s, False, scale), rotate(k, c, s, False)

    @staticmethod
    def backward(ctx, dq, dk):
        c, s = ctx.saved_tensors
        pair = rotate_qk(dq, dk, c, s, ctx.scale, True)
        if pair is None:
            pair = rotate(dq, c, s, True, ctx.scale), rotate(dk, c, s, True)
        gradients = (*pair, None, None)
        return (*gradients, None) if len(ctx.needs_input_grad) == 5 else gradients


@triton.jit
def _swiglu(G, U, DY, Y, DU, PRODUCT, n, BACK: tl.constexpr, REBUILD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + i, i < n, 0).to(tl.float32)
    u = tl.load(U + i, i < n, 0).to(tl.float32)
    act = round_bf16(g / (1.0 + tl.exp(-g))).to(tl.float32)
    if BACK:
        if REBUILD:
            tl.store(PRODUCT + i, round_bf16(act * u), i < n)
        dy = tl.load(DY + i, i < n, 0).to(tl.float32)
        tl.store(Y + i, round_bf16(dy * u), i < n)
        tl.store(DU + i, round_bf16(dy * act), i < n)
    else:
        tl.store(Y + i, round_bf16(act * u), i < n)


def gated_product(gate, up):
    if (result := swiglu(gate, up)) is not None:
        return result
    out = torch.empty_like(gate)
    _swiglu[(triton.cdiv(gate.numel(), 512),)](
        gate, up, up, out, out, out, gate.numel(), False, False, 512, enable_fp_fusion=False
    )
    return out


def gated_gradient(gate, up, grad, product=None):
    if (result := swiglu(gate, up, grad, product)) is not None:
        return result
    dg, du = torch.empty_like(gate), torch.empty_like(up)
    _swiglu[(triton.cdiv(gate.numel(), 512),)](
        gate,
        up,
        grad.contiguous(),
        dg,
        du,
        product if product is not None else du,
        gate.numel(),
        True,
        product is not None,
        512,
        enable_fp_fusion=False,
    )
    # The sigmoid approximation moves some BF16 derivatives by one ULP.
    # Fuse both product gradients and reconstruction, then let ATen apply
    # the same SiLU derivative as the ordinary feed-forward path.
    return torch.ops.aten.silu_backward.default(dg, gate), du


class GatedDown(torch.autograd.Function):
    """Keep the two column outputs. Rebuild only the pointwise product for the down weight gradient."""

    @staticmethod
    def forward(ctx, gate, up, weight, fp8=False, group=None):
        ctx.fp8 = fp8
        ctx.save_for_backward(gate, up, weight)
        product = gated_product(gate, up)
        if group is not None:
            return row_sum(product, len(weight), down_projector(product, weight, fp8), group, scatter=True)
        if fp8:
            return fp8_forward(product, weight)[0]
        return torch.nn.functional.linear(product, weight)

    @staticmethod
    def backward(ctx, grad):
        gate, up, weight = ctx.saved_tensors
        product = torch.empty_like(gate)
        dg, du = gated_gradient(gate, up, input_gradient(grad, weight, ctx.fp8), product)
        dw = grad.flatten(0, -2).T @ product.flatten(0, -2)
        return dg, du, dw, *([None] * (len(ctx.needs_input_grad) - 3))


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        return gated_product(gate, up)

    @staticmethod
    def backward(ctx, grad):
        gate, up = ctx.saved_tensors
        return gated_gradient(gate, up, grad)


def mlp_forward(self, x):
    gate, up = paired_columns(self, x)
    if gate.is_cuda and gate.dtype == up.dtype == torch.bfloat16 and gate.is_contiguous() and up.is_contiguous():
        return self.down_proj(_SwiGLU.apply(gate, up))
    return self.down_proj(self.act_fn(gate) * up)
