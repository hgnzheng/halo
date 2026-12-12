"""One input-gradient reduction per set of attention or MLP columns."""

import logging
from functools import lru_cache

import torch
import torch.nn.functional as F

from halo.distributed.tensor_parallel.muse_glimmer.sequence_parallel import column_weight_gradients
from halo.kernels.lowp.deepgemm_cast_triton import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    cast_rows_to_fp8,
    cast_weight_blocks_to_fp8,
)

logger = logging.getLogger(__name__)

FP8_RESERVE = 512 << 20


def fp8_workspace(rows, hidden, intermediate):
    """Peak extra storage for one DeepGEMM call, including scale repacking.

    Only one weight is converted at a time. Budget two copies of each scale
    array, a row map and a 128 MiB allowance for backend scratch.
    """
    width = max(hidden, intermediate)
    return (
        hidden * intermediate
        + rows * width
        + 4 * rows
        + 8 * (rows * (width // 128) + (hidden // 128) * (intermediate // 128))
        + (128 << 20)
    )


def fp8_shape(rows, hidden, intermediate):
    return (
        0 < rows <= 8192
        and rows % 128 == 0
        and min(hidden, intermediate) > 0
        and hidden % 128 == intermediate % 128 == 0
        and fp8_workspace(rows, hidden, intermediate) <= FP8_RESERVE
    )


@lru_cache(maxsize=2)
def _report_fp8(gradient):
    logger.info("Muse DeepGEMM FP8 executed %s", "dX" if gradient else "forward")


def _eligible(x, weights):
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.size(-1) > 0
        and fp8_shape(x.numel() // x.size(-1), x.size(-1), weights[0].size(0))
        and weights[0].ndim == 2
        and weights[0].size(1) == x.size(-1)
        and all(w.device == x.device and w.dtype == x.dtype and w.shape == weights[0].shape for w in weights)
    )


def _cast(x, gradient):
    index = torch.arange(len(x), device=x.device, dtype=torch.int32)
    floor = GRADIENT_AMAX_FLOOR if gradient else REFERENCE_AMAX_FLOOR
    return cast_rows_to_fp8(x, index, x.size(1), amax_floor=floor)


def _weight(w):
    # The strided block cast can read W.T directly for dX. Never retain a
    # converted FSDP weight across calls or materialize a BF16 transpose.
    data, scales = cast_weight_blocks_to_fp8(w.unsqueeze(0))
    return data[0], scales[0]


def _product(lhs, rhs, out, gradient):
    import deep_gemm  # noqa: PLC0415 - optional CUDA backend

    deep_gemm.fp8_gemm_nt(lhs, rhs, out)
    _report_fp8(gradient)


def fp8_forward(x, *weights, gradient=False):
    if not _eligible(x, weights):
        return tuple(F.linear(x, w) for w in weights)
    rows = x.flatten(0, -2)
    operand = _cast(rows, gradient)

    def project(w):
        out = x.new_empty(len(rows), w.size(0))
        _product(operand, _weight(w), out, gradient)
        return out.view(*x.shape[:-1], -1)

    return tuple(project(w) for w in weights)


def down_projector(x, weight, fp8):
    # Quantize the weight only once for both halves.
    if fp8 and _eligible(x, (weight,)) and (x.size(-2) < 2048 or x.numel() // x.size(-1) % 256 == 0):
        rhs = _weight(weight)
        return lambda src, dst: _product(_cast(src, False), rhs, dst, False)
    return lambda src, dst: torch.mm(src, weight.T, out=dst)


def input_gradient(grad, weight, fp8):
    return fp8_forward(grad, weight.T, gradient=True)[0] if fp8 else grad @ weight


def _packed(weights):
    # Only graph inputs backed by the same dense static slab may be joined.
    first = weights[0]
    if not first.is_contiguous():
        return None
    offset = first.storage_offset()
    base = first.untyped_storage().data_ptr()
    for w in weights:
        if not (w.is_contiguous() and w.untyped_storage().data_ptr() == base and w.storage_offset() == offset):
            return None
        offset += w.numel()
    return first.as_strided((sum(len(w) for w in weights), first.size(1)), first.stride())


def project_pair(x, gate, up, fp8):
    if fp8:
        return fp8_forward(x, gate, up)
    if (slab := _packed((gate, up))) is not None and gate.shape == up.shape:
        # Batched matmul keeps the two SwiGLU inputs contiguous.
        stack = slab.view(2, *gate.shape)
        out = torch.bmm(x.flatten(0, -2).expand(2, -1, -1), stack.transpose(1, 2))
        return tuple(t.view(*x.shape[:-1], -1) for t in out.unbind())
    return F.linear(x, gate), F.linear(x, up)


class PairedColumns(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, group, fp8, fp8_dx=False):
        ctx.fp8_dx = fp8 and fp8_dx
        ctx.save_for_backward(x, gate, up)
        ctx.group = group
        return project_pair(x, gate, up, fp8)

    @staticmethod
    def backward(ctx, dg, du):
        x, gate, up = ctx.saved_tensors
        # Both projections consume the very same replicated hidden state.
        dx = input_gradient(dg, gate, ctx.fp8_dx).add_(input_gradient(du, up, ctx.fp8_dx))
        dwg, dwu = column_weight_gradients(x, dx, (dg, du), ctx.group)
        return dx, dwg, dwu, *([None] * (len(ctx.needs_input_grad) - 3))


def paired_columns(module, x):
    gate, up = module.gate_proj, module.up_proj
    if getattr(module, "_paired_columns", False) and x.is_cuda and x.dtype == torch.bfloat16:
        mesh = gate.weight.device_mesh
        if mesh.ndim != 1 or up.weight.device_mesh != mesh:
            raise RuntimeError("MLP columns must be unsharded over the data ranks")
        g, u = gate.weight.to_local(), up.weight.to_local()
        if g.dtype == u.dtype == x.dtype:
            return PairedColumns.apply(x, g, u, mesh.get_group(), module._fp8_columns)
    return gate(x), up(x)


class AttentionColumns(torch.autograd.Function):
    """One input-gradient SUM for Q, K, V and the output gate on the same two ranks."""

    @staticmethod
    def forward(ctx, group, x, q, k, v, gate):
        ctx.group = group
        ctx.save_for_backward(x, q, k, v, gate)
        weights = q, k, v, gate
        if (slab := _packed(weights)) is not None:
            return F.linear(x, slab).split([len(w) for w in weights], dim=-1)
        return tuple(F.linear(x, w) for w in weights)

    @staticmethod
    def backward(ctx, *grads):
        x, *weights = ctx.saved_tensors
        # Summing on each rank first changes BF16 association. Keep all four products in BF16.
        dx = grads[-1] @ weights[-1]
        for i in (2, 1, 0):
            dx.add_(grads[i] @ weights[i])
        dw = column_weight_gradients(x, dx, grads, ctx.group)
        return None, dx, *dw
