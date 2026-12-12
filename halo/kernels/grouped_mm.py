"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

from itertools import accumulate

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.runtime.device_caps import capability

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_product(mat_a, mat_b, *, offs):
    """Use dense BF16 products on SM120, outside the SM9x/10x grouped kernel contract."""
    if mat_a.is_cuda and offs is not None and capability(mat_a.device) == (12, 0):
        return segmented_product(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def remember_segments(offs, counts):
    """The unpadded dispatch already returned exact per-expert slot counts on the host."""
    if not offs.is_inference():
        offs._halo_segments = offs._version, tuple(accumulate(counts))


def _host_ends(offs):
    cached = getattr(offs, "_halo_segments", None)
    return cached[1] if cached is not None and cached[0] == offs._version else None


def merge_expert_offsets(first, second):
    """Preserve the group ends when split dispatch restores the weight-gradient row order."""
    merged = first + second
    a, b = _host_ends(first), _host_ends(second)
    if a is not None and b is not None and not merged.is_inference():
        merged._halo_segments = merged._version, tuple(x + y for x, y in zip(a, b, strict=True))
    return merged


def segmented_product(mat_a, mat_b, offs):
    ends = _host_ends(offs)
    if ends is None:
        ends = offs.tolist()
    spans = list(zip([0, *ends[:-1]], ends, strict=True))
    with torch.autocast(mat_a.device.type, enabled=False):
        if mat_b.ndim == 3:
            return torch.cat([mat_a[a:b] @ bank for (a, b), bank in zip(spans, mat_b.unbind(), strict=True)])
        return torch.stack([mat_a[:, a:b] @ mat_b[a:b] for a, b in spans])


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = grouped_product(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = grouped_product(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs, saved_output):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        if saved_output is not None:
            return saved_output
        return grouped_product(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None, None


def grouped_mm(mat_a, mat_b, *, offs=None, saved_output=None):
    """Replay an optional detached product of the same operands with the usual input and bank gradients."""
    return _GroupedMMFunction.apply(mat_a, mat_b, offs, saved_output)
