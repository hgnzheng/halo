"""Hopper DeepGEMM routed experts. FP32 masters, E4M3 1x128 activation and
128x128 weight blocks with FP32 scales, BF16 output and BF16 weight gradients.
The optional FP8 input gradient uses the same quantized blocks, transposed."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.deepgemm_cast_triton import (
    GRADIENT_AMAX_FLOOR,
    REFERENCE_AMAX_FLOOR,
    cast_rows_to_fp8,
    cast_weight_blocks_to_fp8,
)
from halo.kernels.lowp.quantization import WeightVersionCache


class _PackedBanks(WeightVersionCache):
    """Admit a stable subset of banks. A rotating LRU misses on a sequential sweep."""

    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def admit(self, master, key, packed):
        # Weights are weakly held. Count actual storage including FP32 block scales.
        def size(value):
            return sum(t.untyped_storage().nbytes() for t in value)

        self._entries.pop(id(master), None)
        used = sum(
            size(value) for _, fingerprint, value in list(self._entries.values())
            if fingerprint[-2] == master.device
        )
        if used + size(packed) <= self.limit:
            self.put(master, key, packed)

    def clear(self):
        self._entries.clear()


_weights = _PackedBanks(512 << 20)


def clear_fp8_banks():
    _weights.clear()


@lru_cache(maxsize=1)
def _backend():
    import deep_gemm  # noqa: PLC0415 (optional Hopper runtime)

    return deep_gemm


def _weight_operand(master, transpose):
    """Always key by the live parameter. A transpose view has a different identity."""
    # Restrict reuse to a single producer stream. Quantization on another stream must
    # not race a first use; keeping both entries alive is unnecessary for EP8.
    stream = torch.cuda.current_stream(master.device).cuda_stream if master.is_cuda else None
    key = master._version, master.data_ptr(), master.shape, master.stride(), master.device, stream
    cacheable = isinstance(master, torch.nn.Parameter) and master.is_leaf and env_flag("HALO_OPT_HF_FP8_WEIGHT_CACHE", True)
    packed = _weights.get(master, key) if cacheable else None
    if packed is None:
        if transpose:
            # A transposed square block has the same maximum. Write dX's RHS
            # directly, without first allocating a second packed orientation.
            return cast_weight_blocks_to_fp8(master)
        # Hopper's NT kernel requires a contiguous [E,N,K] RHS.
        packed = cast_weight_blocks_to_fp8(master.transpose(1, 2))
        if cacheable:
            _weights.admit(master, key, packed)
    # Each input gradient consumes its transposed bank just once per step.
    # Keep the forward operand for replay, release the transpose after this GEMM.
    return tuple(t.transpose(1, 2).contiguous() for t in packed) if transpose else packed


def _row_layout(offsets, rows, align):
    """Pack live rows into aligned expert segments, sizing by a host bound.
    Repeated offsets (empty experts) cost no segment. No GPU count is read on the host."""
    stream = torch.cuda.current_stream(offsets.device).cuda_stream if offsets.is_cuda else None
    version = None if offsets.is_inference() else offsets._version
    key = version, offsets.data_ptr(), rows, align, stream
    cached = getattr(offsets, "_halo_hopper_layout", None)
    if version is not None and cached is not None and cached[0] == key:
        return cached[1]
    ends = offsets.to(torch.long)
    counts = ends.diff(prepend=ends.new_zeros(1))
    torch._assert_async(((counts >= 0).all() & (ends[-1] == rows)), "invalid expert offsets")
    segments = (counts + align - 1) // align * align
    # Sum of ceil(count / align) is at most floor((rows + E*(align-1)) / align).
    host_counts = getattr(offsets, "_halo_host_expert_counts", None)
    if host_counts is None:
        capacity = (rows + len(offsets) * (align - 1)) // align * align
    else:
        capacity = sum((count + align - 1) // align * align for count in host_counts)
        torch._assert_async(segments.sum() == capacity, "DeepEP padded extent disagrees with expert offsets")
    ids = torch.arange(len(offsets), device=offsets.device).repeat_interleave(counts, output_size=rows)
    positions = torch.arange(rows, device=offsets.device)
    dst = positions + ((segments - counts).cumsum(0) - (segments - counts))[ids]
    src = torch.full((capacity,), -1, dtype=torch.int32, device=offsets.device)
    groups = torch.full_like(src, -1)
    src[dst] = positions.int()
    groups[dst] = ids.int()
    layout = dst, src, groups
    if version is not None:
        offsets._halo_hopper_layout = key, layout
    return layout


def fp8_wire_operand(x):
    """Each source row has a contiguous FP32 scale for each 128-value E4M3 block."""
    src = torch.arange(x.shape[0], device=x.device, dtype=torch.int32)
    return cast_rows_to_fp8(x, src, x.shape[1], REFERENCE_AMAX_FLOOR)


@triton.jit(do_not_specialize=["rows", "stride_row", "stride_col"])
def _route_fp8_kernel(
    q, sf, tokens, experts, out, scale, rows, stride_row, stride_col, BLOCK: tl.constexpr, WIDTH: tl.constexpr
):
    # One gather duplicates rank-local routes and transposes the scales directly into TMA layout.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    group = tl.program_id(1)
    col = group * 128 + tl.arange(0, 128)
    src = tl.load(tokens + row)
    live = tl.load(experts + row) >= 0
    x = tl.load(q + src[:, None] * WIDTH + col[None, :], mask=live[:, None], other=0)
    s = tl.load(sf + src * stride_row + group * stride_col, mask=live, other=1.0)
    tl.store(out + row[:, None] * WIDTH + col[None, :], x)
    tl.store(scale + group * rows + row, s)


def route_fp8(operand, plan):
    """Receive rows are rank-major. Write each route once into its final expert row."""
    q, sf = operand
    rows, width = plan.token_indices.numel(), q.shape[1]
    if (
        q.dtype != torch.float8_e4m3fn or sf.dtype != torch.float32
        or not q.is_contiguous() or sf.shape != (q.size(0), width // 128)
        or width % 128 or rows % 128
    ):
        raise ValueError("DeepEP FP8 requires contiguous E4M3 rows with one FP32 scale per 128 values")
    packed = q.new_empty((rows, width))
    scale = sf.new_empty((width // 128, rows))
    if rows:
        _route_fp8_kernel[(rows // 16, width // 128)](
            q.view(torch.uint8), sf, plan.token_indices, plan.expert_ids,
            packed.view(torch.uint8), scale, rows, *sf.stride(), BLOCK=16, WIDTH=width, num_warps=1,
        )
    return packed, scale.T


def prepare_fp8_segments(plan):
    """Label all rows, including the tail of each 128-row tile, so no GEMM output is undefined."""
    if 128 % _backend().get_m_alignment_for_contiguous_layout():
        raise ValueError("DeepGEMM requires a row alignment incompatible with the 128-row dispatch")
    rows = plan.expert_ids.numel()
    # Each occupied tile starts with a live route. Empty experts own zero tiles.
    groups = plan.expert_ids[::128, None].expand(-1, 128).to(torch.int32).contiguous().view(-1)
    identity = torch.arange(rows, device=groups.device, dtype=torch.int32)
    plan.offsets._halo_fp8_segments = identity, groups


def _aligned_projection(a, master, groups, transpose):
    n = master.shape[1 if transpose else 2]
    out = a[0].new_empty((groups.numel(), n), dtype=torch.bfloat16)
    _backend().m_grouped_fp8_gemm_nt_contiguous(a, _weight_operand(master, transpose), out, groups)
    return out


def dispatched_gate_up(operand, master, plan):
    """Consume the native wire values directly. Only the rank-to-expert permutation reads them."""
    _, groups = plan.offsets._halo_fp8_segments
    return _aligned_projection(route_fp8(operand, plan), master, groups, False)


def packed_projection(x, master, offsets, *, transpose=False):
    k, n = master.shape[1:]
    if transpose:
        k, n = n, k
    if x.ndim != 2 or x.shape[1] != k or k % 128 or n % 128 or offsets.shape != (master.shape[0],):
        raise ValueError("Hopper FP8 needs one offset per expert and 128-aligned K and N")
    if x.shape[0] == 0:
        return x.new_empty((0, n))
    dg = _backend()
    floor = GRADIENT_AMAX_FLOOR if transpose else REFERENCE_AMAX_FLOOR
    if (segments := getattr(offsets, "_halo_fp8_segments", None)) is not None:
        src, groups = segments
        q, scale = cast_rows_to_fp8(x, src, k, floor)
        return _aligned_projection((q, dg.get_mn_major_tma_aligned_tensor(scale)), master, groups, transpose)
    align = dg.get_m_alignment_for_contiguous_layout()
    dst, src, groups = _row_layout(offsets, x.shape[0], align)
    q, scale = cast_rows_to_fp8(x, src, k, floor)
    # The SM90 kernel consumes a TMA-aligned column-major activation scale.
    a = q, dg.get_mn_major_tma_aligned_tensor(scale)
    b = _weight_operand(master, transpose)
    out = x.new_empty((src.numel(), n), dtype=torch.bfloat16)
    dg.m_grouped_fp8_gemm_nt_contiguous(a, b, out, groups)
    return out.index_select(0, dst)


class _FP8ExpertMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, master, offsets):
        ctx.save_for_backward(x, master, offsets)
        ctx.fp8_dx = env_flag("HALO_OPT_HF_FP8_DX")
        return packed_projection(x, master, offsets)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, master, offsets = ctx.saved_tensors
        dx, dw = ctx.needs_input_grad[:2]
        grad_dtype = getattr(master, "grad_dtype", None) or master.dtype
        if not x.shape[0]:
            return (
                torch.zeros_like(x) if dx else None,
                torch.zeros_like(master, dtype=grad_dtype) if dw else None,
                None,
            )
        grad = grad.to(x.dtype).contiguous()
        if ctx.fp8_dx and dx:
            gx = packed_projection(grad, master, offsets, transpose=True)
            _, gw = grouped_mm_grads(x.contiguous(), master, grad, offsets, False, dw)
        else:
            bank = master.to(x.dtype) if dx else master
            gx, gw = grouped_mm_grads(x.contiguous(), bank, grad, offsets, dx, dw)
        return gx, gw.to(grad_dtype) if dw else None, None


def fp8_expert_mm(x, master, offs):
    if (
        not x.is_cuda
        or torch.cuda.get_device_capability(x.device) != (9, 0)
        or x.dtype != torch.bfloat16
        or master.dtype != torch.float32
        or master.ndim != 3
    ):
        raise ValueError("FP8 MoE requires SM90, BF16 activations and FP32 expert banks")
    return _FP8ExpertMM.apply(x, master, offs.to(torch.int32))
