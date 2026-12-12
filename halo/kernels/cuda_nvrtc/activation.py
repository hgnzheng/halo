"""BF16 Muse sandwich normalization and gated projection products."""

import math

import torch

from halo.kernels.cuda_nvrtc.runtime import aligned, module

_UNIT = "fused_rmsnorm_swiglu"


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps, lib):
        rows = x.numel() // x.shape[-1]
        y, inv = torch.empty_like(x), x.new_empty(rows, dtype=torch.float32)
        ctx.lib = lib
        ctx.full = int(weight.dtype == torch.float32)
        lib.launch(
            "residual_norm", rows, x, residual, weight, y, inv, x.shape[-1] // 8, float(eps), ctx.full, threads=512
        )
        ctx.save_for_backward(x, weight, inv)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight, inv = ctx.saved_tensors
        rows, cols = inv.numel(), x.shape[-1]
        groups = min(rows, 512)
        dy = grad.contiguous()
        if dy.data_ptr() % 16:
            dy = dy.clone()
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        partial = inv.new_empty((groups, cols))
        ctx.lib.launch("norm_grad", groups, dy, x, weight, inv, dx, partial, rows, cols // 8, ctx.full, threads=512)
        ctx.lib.launch("weight_grad", (cols + 255) // 256, partial, dw, groups, cols, ctx.full)
        return dx, grad, dw, None, None


def residual_norm(x, residual, weight, eps, fallback):
    lib = module(_UNIT, x)
    if (
        lib is not None
        and x.shape == residual.shape
        and x.dtype == residual.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.shape == (x.shape[-1],)
        and 0 < x.shape[-1] <= 2 * 512 * 8  # Two vectors per thread.
        and x.shape[-1] % 8 == 0
        and 0 < x.numel() // x.shape[-1] < 2**31 - 512
        and aligned(x, residual, weight)
    ):
        return _ResidualNorm.apply(x, residual, weight, eps, lib)
    return residual + fallback(x, weight, eps=eps, weight_offset=1.0)


def swiglu(gate, up, grad=None, product=None):
    lib = module(_UNIT, gate)
    if (
        lib is None
        or not 0 < gate.numel() < 8 * 2**31
        or gate.numel() % 8
        or gate.dtype != torch.bfloat16
        or any(
            t.shape != gate.shape or t.dtype != gate.dtype or not aligned(gate, t)
            for t in (up, grad, product)
            if t is not None
        )
    ):
        return None
    n = gate.numel() // 8
    if grad is None:
        product = torch.empty_like(gate)
        dg = du = None
    else:
        dg, du = torch.empty_like(gate), torch.empty_like(up)
    lib.launch("swiglu", (n + 255) // 256, gate, up, grad, product, dg, du, n)
    return product if grad is None else (dg, du)


def rotate_qk(q, k, c, s, scale, back):
    """Combine both 128-wide rotations, including the layout change, in one launch."""
    lib = module(_UNIT, q)
    if lib is None or type(scale) not in (float, int):
        return None
    # Rotary's caller validates the table shapes. Gradients need not share
    # the projections' strides. Reject views outside the 32-bit offset range.
    batch, heads, tokens, width = q.shape
    if (
        width != 128
        or k.ndim != 4
        or k.size(0) != batch
        or k.shape[2:] != q.shape[2:]
        or c.ndim != 3
        or c.size(0) not in (1, batch)
        or c.shape != s.shape
        or c.shape[1:] != q.shape[2:]
        or not 0 < heads + k.size(1) < 65536
        or not 0 < batch < 65536
        or tokens == 0
        or any(
            x.device != q.device
            or x.dtype != torch.bfloat16
            or x.stride(-1) != 1
            or x.is_neg()
            or x.numel() >= 2**31
            or x.untyped_storage().nbytes() >= 2**32
            or max(x.stride()) >= 2**31
            for x in (q, k, c, s)
        )
    ):
        return None
    oq, ok = q.new_empty(q.shape), k.new_empty(k.shape)
    lib.launch(
        "rotate_qk",
        (tokens, heads + k.size(1), batch),
        q,
        k,
        c,
        s,
        oq,
        ok,
        heads,
        *q.stride()[:3],
        *k.stride()[:3],
        c.stride(0) if c.size(0) > 1 else 0,
        c.stride(1),
        s.stride(0) if s.size(0) > 1 else 0,
        s.stride(1),
        float(scale),
        int(back),
        threads=128,
    )
    return oq, ok


class _AttentionGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, lib):
        y, sigmoid = torch.empty_like(x), torch.empty_like(x)
        n = x.numel() // 8
        lib.launch("attention_gate", (n + 255) // 256, x, gate, y, sigmoid, x.size(-1) // 8, gate.stride(-2) // 8, n)
        ctx.save_for_backward(x, sigmoid)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, sigmoid = ctx.saved_tensors
        return grad * sigmoid, torch.ops.aten.sigmoid_backward(grad * x, sigmoid), None


def attention_gate(x, gate):
    lib = module(_UNIT, x)
    if (
        lib is not None
        and x.dtype == gate.dtype == torch.bfloat16
        and x.shape == gate.shape
        and x.ndim == 3
        and x.device == gate.device
        and not (x.is_neg() or gate.is_neg())
        and aligned(x)
        and gate.stride(-1) == 1
        and gate.stride(-2) % 8 == 0
        and x.size(-1) % 8 == 0
        and gate.data_ptr() % 16 == 0
        and gate.stride(-2) >= x.size(-1)
        and (len(gate) == 1 or gate.stride(0) == gate.size(1) * gate.stride(1))
        and 0 < gate.stride(1) * gate.size(1) * len(gate) < 8 * 2**31
        and x.size(-1) > 0
    ):
        return _AttentionGate.apply(x, gate, lib)
    return x * gate.sigmoid()


def check_activation(device):
    """Compare the BF16 forward and adjoint paths using deterministic scratch tensors."""

    def sample(*shape):
        return torch.arange(math.prod(shape), device=device).view(shape).remainder(13).sub(6).to(torch.bfloat16) / 4

    checks = []

    def compare(actual, expected, inputs, dy):
        checks.append((actual == expected).all())
        got = torch.autograd.grad(actual, inputs, dy)
        ref = torch.autograd.grad(expected, inputs, dy)
        checks.extend((a == b).all() for a, b in zip(got, ref, strict=True))

    x = torch.ones((2, 4608), device=device, dtype=torch.bfloat16, requires_grad=True)
    res, w = sample(*x.shape).requires_grad_(), sample(x.size(1)).requires_grad_()
    y = residual_norm(x, res, w, 0.0, None)
    z = x.float()
    ref = res + (z * z.square().mean(-1, keepdim=True).rsqrt() * (1 + w.float())).bfloat16()
    compare(y, ref, (x, res, w), sample(*x.shape))

    g, u = sample(3, 72).requires_grad_(), sample(3, 72).flip(1).requires_grad_()
    dy = sample(*g.shape)
    expected = torch.nn.functional.silu(g) * u
    product = torch.empty_like(g)
    dg, du = swiglu(g, u, dy, product)
    ref_g, ref_u = torch.autograd.grad(expected, (g, u), dy)
    checks.extend(
        [(swiglu(g, u) == expected).all(), (product == expected).all(), (dg == ref_g).all(), (du == ref_u).all()]
    )
    gate = sample(2, 7, 48)[:, :, 16:].requires_grad_()
    value = sample(*gate.shape).requires_grad_()
    compare(attention_gate(value, gate), value * gate.sigmoid(), (value, gate), sample(*value.shape))
    # Unequal head counts, shared positions and distinct sine halves
    # exercise the transpose and the adjoint's swapped table access.
    q = sample(2, 3, 2, 128).transpose(1, 2)
    k = sample(2, 3, 1, 128).transpose(1, 2)
    c, s = sample(1, 3, 128), sample(1, 3, 128).flip(-1)
    for back in (False, True):
        rotated = rotate_qk(q, k, c, s, 1.125, back)
        for x, out, factor in zip((q, k), rotated, (1.125, 1.0), strict=True):
            v = x if back else x * factor
            if back:
                v = v * s
            a, b = v.chunk(2, dim=-1)
            if back:
                expected = (x * c + torch.cat((b, -a), dim=-1)) * factor
            else:
                expected = v * c + torch.cat((-b, a), dim=-1) * s
            checks.append((out == expected).all())
    return bool(torch.stack(checks).all())
