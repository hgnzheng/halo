"""ReLU² and packed SwiGLU on expert-major rows. Backward can also rebuild the down-projection input."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.cuda_nvrtc.runtime import warmed


@triton.jit
def _activation_kernel(
    X,
    Grad,
    DX,
    Y,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    GRAD_STRIDE: tl.constexpr,
    SWIGLU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < WIDTH
    offset = row * WIDTH + col
    gate = tl.load(X + row * STRIDE + col, mask, 0.0).to(tl.float32)
    if Grad is not None:
        grad = tl.load(Grad + row * GRAD_STRIDE + col, mask, 0.0).to(tl.float32)
    if SWIGLU:
        up = tl.load(X + row * STRIDE + WIDTH + col, mask, 0.0).to(tl.float32)
        sigmoid = 1.0 / (1.0 + tl.exp2(gate * -1.4426950408889634))
        # Eager BF16 rounds the SiLU output and its incoming gradient separately.
        silu = (gate * sigmoid).to(tl.bfloat16).to(tl.float32)
        if Y is not None:
            tl.store(Y + offset, silu * up, mask)
        if Grad is not None:
            dsilu = (grad * up).to(tl.bfloat16).to(tl.float32)
            dgate = dsilu * sigmoid * (1.0 + gate * (1.0 - sigmoid))
            tl.store(DX + row * (2 * WIDTH) + col, dgate, mask)
            tl.store(DX + row * (2 * WIDTH) + WIDTH + col, grad * silu, mask)
    else:
        relu = tl.where(gate <= 0.0, 0.0, gate)
        if Y is not None:
            tl.store(Y + offset, relu * relu, mask)
        if Grad is not None:
            tl.store(DX + offset, tl.where(gate <= 0.0, 0.0, grad * (2.0 * gate)), mask)


def _launch(x, grad, swiglu, save_activation):
    rows, cols = x.shape
    width = cols // 2 if swiglu else cols
    y = x.new_empty((rows, width)) if save_activation else None
    dx = x.new_empty(x.shape) if grad is not None else None
    if grad is not None and grad.stride(1) != 1:
        grad = grad.contiguous()
    grad_stride = grad.stride(0) if grad is not None else 0
    module = warmed("moe", x)
    if module is not None and not swiglu:
        module.launch("relu2", (x.numel() + 255) // 256, 256, (x, grad, y, dx, rows, width, x.stride(0), grad_stride))
        return dx, y
    _activation_kernel[(rows, triton.cdiv(width, 1024))](x, grad, dx, y, width, x.stride(0), grad_stride, swiglu, 1024)
    return dx, y


class _ExpertActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, swiglu):
        ctx.save_for_backward(x)
        ctx.swiglu = swiglu
        return _launch(x, None, swiglu, True)[1]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return _launch(x, grad, ctx.swiglu, False)[0], None


def _supports_activation(x, swiglu):
    if swiglu and x.shape[-1] % 2:
        raise ValueError("Packed SwiGLU requires equal gate and up widths")
    return x.is_cuda and x.dtype == torch.bfloat16 and x.ndim == 2 and x.stride(1) == 1 and x.numel() > 0


def expert_activation(x, swiglu=False):
    """Apply ReLU² to the up projection or SwiGLU to packed [gate | up] rows."""
    if _supports_activation(x, swiglu):
        return _ExpertActivation.apply(x, swiglu)
    if swiglu:
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up
    return x.relu().square()


def expert_activation_backward(x, grad, swiglu=False, *, save_activation=False):
    """Return the projection gradient and, when requested, the activation for the weight gradient."""
    if _supports_activation(x, swiglu):
        width = x.shape[-1] // 2 if swiglu else x.shape[-1]
        if grad.shape != (x.size(0), width) or grad.dtype != x.dtype or grad.device != x.device:
            raise ValueError("Expected a matching BF16 activation gradient")
        return _launch(x, grad, swiglu, save_activation)
    if swiglu:
        gate, up = x.chunk(2, dim=-1)
        silu = F.silu(gate)
        dx = torch.cat((torch.ops.aten.silu_backward(grad * up, gate), grad * silu), dim=-1)
        return dx, silu * up if save_activation else None
    relu = x.relu()
    return grad * (2 * relu), relu.square() if save_activation else None
