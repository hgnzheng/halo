"""Expert-sorted routing for the grouped-GEMM MoE compute. On CUDA a counting sort in three Triton launches, sized by
the dispatch's host-side receive counts or, at ``ep_size`` 1, by every slot; off CUDA the torch construction."""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.cuda_nvrtc.routing import sort_slots
from halo.kernels.grouped_mm import remember_segments
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.moe_permute import build_inv_map
from halo.runtime.device_caps import capability

# Whole rows of the padded top_k, so every slot of a row lands in the one program that builds its ``inv_map``.
_BLOCK_SLOTS = 1024
_LANE_BITS = (_BLOCK_SLOTS - 1).bit_length()
# Elements of one scan tile, blocks x padded local experts.
_SCAN_TILE = 2048
RECEIVE_COUNTS_DISAGREE = "DeepEP receive counts disagree with the received expert ids"
# At ep_size 1 no dispatch pads, so an id outside the local range came from the routing itself.
NONLOCAL_EXPERT_ID_MESSAGE = (
    "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
)


@triton.jit
def _block_slots(experts_ptr, n_rows, n_local, TOP_K: tl.constexpr, K_PAD: tl.constexpr, ROWS: tl.constexpr):
    # This program's ROWS rows as ROWS * K_PAD lanes in slot order; lanes past TOP_K or the last row hold no slot.
    lane = tl.arange(0, ROWS * K_PAD)
    row = tl.program_id(0).to(tl.int64) * ROWS + lane // K_PAD
    k = lane % K_PAD
    exists = (row < n_rows) & (k < TOP_K)
    slot = row * TOP_K + k
    expert = tl.load(experts_ptr + slot, mask=exists, other=-1)
    local = exists & (expert >= 0) & (expert < n_local)
    return lane, slot, exists, expert, local


# The row, block and slot counts change every dispatch; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_rows"])
def _histogram_kernel(
    experts_ptr,
    hist_ptr,
    n_rows,
    n_local,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
):
    # hist[b, e] = the local slots of block b routed to expert e.
    _, _, _, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    counts = tl.histogram(tl.where(local, expert, 0).to(tl.int32), E_PAD, mask=local)
    tl.store(hist_ptr + tl.program_id(0).to(tl.int64) * E_PAD + tl.arange(0, E_PAD), counts)


@triton.jit
def _scan(
    hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid,
    E_PAD: tl.constexpr, CHUNK: tl.constexpr, ALIGN: tl.constexpr,
):
    # offs[e] = the end of expert e's group, its slots and every lower expert's summed over the blocks.
    # shift[b, e] = where block b's first expert-e slot lands, minus that slot's position in the block's sorted order.
    # ok = the local slots number n_valid, the host count that sized the outputs.
    e = tl.arange(0, E_PAD)
    totals = tl.zeros((E_PAD,), dtype=tl.int32)
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        h = tl.load(hist_ptr + b[:, None] * E_PAD + e[None, :], mask=(b < n_blocks)[:, None], other=0)
        totals += tl.sum(h, axis=0)
    # Legacy DeepEP aligns each expert count, but the receive is still deduplicated per rank.
    if ALIGN > 1:
        totals = (totals + ALIGN - 1) // ALIGN * ALIGN
    end = tl.cumsum(totals, axis=0)
    tl.store(offs_ptr + e, end, mask=e < n_local)
    running = end - totals
    for b0 in range(0, n_blocks, CHUNK):
        b = b0 + tl.arange(0, CHUNK)
        tile = b[:, None] * E_PAD + e[None, :]
        in_range = (b < n_blocks)[:, None]
        h = tl.load(hist_ptr + tile, mask=in_range, other=0)
        block_start = running[None, :] + tl.cumsum(h, axis=0) - h
        first_in_block = tl.cumsum(h, axis=1) - h
        tl.store(shift_ptr + tile, block_start - first_in_block, mask=in_range)
        running += tl.sum(h, axis=0)
    tl.store(ok_ptr, (tl.sum(totals, axis=0) == n_valid).to(tl.int32))


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _scan_kernel(
    hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
):
    _scan(hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD, CHUNK, 1)


@triton.jit(do_not_specialize=["n_blocks", "n_valid"])
def _aligned_scan_kernel(
    hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD: tl.constexpr, CHUNK: tl.constexpr
):
    _scan(hist_ptr, offs_ptr, shift_ptr, ok_ptr, n_blocks, n_local, n_valid, E_PAD, CHUNK, 128)


@triton.jit(do_not_specialize=["n_rows", "n_valid"])
def _place_kernel(
    experts_ptr,
    shift_ptr,
    dest_ptr,
    sorted_token_ptr,
    sorted_slot_ptr,
    sorted_expert_ptr,
    inv_map_ptr,
    n_rows,
    n_local,
    n_valid,
    TOP_K: tl.constexpr,
    K_PAD: tl.constexpr,
    ROWS: tl.constexpr,
    E_PAD: tl.constexpr,
    LANE_BITS: tl.constexpr,
):
    lane, slot, exists, expert, local = _block_slots(experts_ptr, n_rows, n_local, TOP_K, K_PAD, ROWS)
    pid = tl.program_id(0).to(tl.int64)
    # The block's slots by expert, in slot order within one: (expert, lane) packed in one int64 and sorted, the
    # non-local slots keyed past every expert. A sorted lane's position is its index ``lane``.
    key = tl.where(local, expert, n_local).to(tl.int64)
    packed = tl.sort((key << LANE_BITS) | lane.to(tl.int64))
    s_key = packed >> LANE_BITS
    s_lane = packed - (s_key << LANE_BITS)
    s_local = s_key < n_local
    shift = tl.load(shift_ptr + pid * E_PAD + s_key, mask=s_local, other=0).to(tl.int64)
    s_dest = tl.where(s_local, shift + lane, n_valid)
    s_row = pid * ROWS + s_lane // K_PAD
    s_slot = s_row * TOP_K + s_lane % K_PAD
    tl.store(sorted_token_ptr + s_dest, s_row, mask=s_local)
    tl.store(sorted_slot_ptr + s_dest, s_slot, mask=s_local)
    tl.store(sorted_expert_ptr + s_dest, s_key, mask=s_local)
    # Back in slot order by a sort on the lane (every lane distinct), then each row's sorted positions ascending, its
    # non-local slots last as the sentinel n_valid.
    dest = tl.sort((s_lane << 32) | s_dest) - (lane.to(tl.int64) << 32)
    tl.store(dest_ptr + slot, dest.to(tl.int32), mask=exists)
    row_dest = tl.sort(tl.reshape(dest, ROWS, K_PAD), dim=1)
    tl.store(inv_map_ptr + tl.reshape(slot, ROWS, K_PAD), row_dest, mask=tl.reshape(exists, ROWS, K_PAD))


class RoutingSortPlan(NamedTuple):
    """Integer maps between DeepEP receive slots and contiguous expert groups."""

    token_indices: torch.Tensor
    expert_ids: torch.Tensor
    offsets: torch.Tensor
    inv_map: torch.Tensor
    sorted_slots: torch.Tensor
    destinations: torch.Tensor

    def permute_weights(self, weights: torch.Tensor) -> torch.Tensor:
        return _PermuteRoutingWeights.apply(weights, self.sorted_slots, self.destinations)


class _PermuteRoutingWeights(torch.autograd.Function):
    """Gather the live weights and give each nonlocal slot zero gradient."""

    @staticmethod
    def forward(ctx, weights: torch.Tensor, sorted_slots: torch.Tensor, destinations: torch.Tensor):
        ctx.save_for_backward(destinations)
        ctx.weights_shape = weights.shape
        return weights.reshape(-1).gather(0, sorted_slots)

    @staticmethod
    def backward(ctx, sorted_weights_grad):
        (dest,) = ctx.saved_tensors
        # The zero padded on at n_valid is every non-local slot's gradient. gather, as index_select takes a separate
        # kernel for an index of up to 16 rows: one kernel at every receive size, loaded by the warm-up.
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest)
        return grad.view(ctx.weights_shape), None, None


# Eager under torch.compile, as its kernels are already fused and, traced, the host counts would become graph inputs
# that change every step.
@torch.compiler.disable
def _counting_sort(
    experts: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None, *, aligned=False
) -> RoutingSortPlan:
    plan = _sort_slots(experts, num_local_experts, counts, aligned)
    if counts is not None and not aligned and experts.is_cuda and capability(experts.device) == (12, 0):
        remember_segments(plan.offsets, counts)
    return plan


def _sort_slots(experts, num_local_experts, counts, aligned):
    n_rows, top_k = experts.shape
    device = experts.device
    k_pad = triton.next_power_of_2(top_k)
    rows = _BLOCK_SLOTS // k_pad
    e_pad = triton.next_power_of_2(num_local_experts)
    n_blocks = triton.cdiv(n_rows, rows)
    n_valid = n_rows * top_k if counts is None else sum(counts)
    experts = experts.contiguous()
    if not aligned:
        message = NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE
        if (maps := sort_slots(experts, num_local_experts, n_valid, message)) is not None:
            return RoutingSortPlan(*maps)
    hist = torch.empty((n_blocks, e_pad), dtype=torch.int32, device=device)
    shift = torch.empty_like(hist)
    offs = torch.empty(num_local_experts, dtype=torch.int32, device=device)
    ok = torch.empty(1, dtype=torch.int32, device=device)
    dest = torch.empty(n_rows * top_k, dtype=torch.int32, device=device)
    sorted_slots = torch.empty(n_valid, dtype=torch.int32, device=device)
    sorted_token_idx = torch.empty(n_valid, dtype=torch.long, device=device)
    sorted_expert_ids = torch.empty(n_valid, dtype=experts.dtype, device=device)
    inv_map = torch.empty((n_rows, top_k), dtype=torch.long, device=device)
    block = {"TOP_K": top_k, "K_PAD": k_pad, "ROWS": rows, "E_PAD": e_pad}
    _histogram_kernel[(n_blocks,)](experts, hist, n_rows, num_local_experts, **block)
    if aligned:
        # Pad rows can safely read index 0. Their -1 expert id masks the value and the gradient.
        sorted_slots.zero_()
        sorted_token_idx.zero_()
        sorted_expert_ids.fill_(-1)
    scan = _aligned_scan_kernel if aligned else _scan_kernel
    scan[(1,)](
        hist, offs, shift, ok, n_blocks, num_local_experts, n_valid, E_PAD=e_pad, CHUNK=max(1, _SCAN_TILE // e_pad)
    )
    # A wrong total would write past the outputs the counts sized or leave them short.
    torch._assert_async(ok, NONLOCAL_EXPERT_ID_MESSAGE if counts is None else RECEIVE_COUNTS_DISAGREE)
    _place_kernel[(n_blocks,)](
        experts,
        shift,
        dest,
        sorted_token_idx,
        sorted_slots,
        sorted_expert_ids,
        inv_map,
        n_rows,
        num_local_experts,
        n_valid,
        LANE_BITS=_LANE_BITS,
        num_warps=8,  # Four 64-bit sort keys per thread.
        **block,
    )
    return RoutingSortPlan(sorted_token_idx, sorted_expert_ids, offs, inv_map, sorted_slots, dest)


def aligned_fp8_routing_plan(experts: torch.Tensor, counts: tuple[int, ...]) -> RoutingSortPlan:
    """Sort into 128-row segments. Inverse indices skip padding, whose expert id is -1."""
    if not counts or any(count < 0 or count % 128 for count in counts):
        raise ValueError("FP8 dispatch requires one 128-aligned count per expert")
    return _counting_sort(experts, len(counts), counts, aligned=True)


def _argsort_routing(
    experts: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> RoutingSortPlan:
    """``counts`` sizes the compaction, None when every id is local."""
    n_rows, top_k = experts.shape
    flat_experts = experts.reshape(-1)
    valid = (flat_experts >= 0) & (flat_experts < num_local_experts)
    if counts is None:
        # An id outside the range would be sorted in as an expert of its own, misaligning the groups.
        torch._assert_async(valid.all(), NONLOCAL_EXPERT_ID_MESSAGE)
        valid_idx = torch.arange(flat_experts.numel(), device=experts.device)
    else:
        num_valid = sum(counts)
        # A count that disagrees with the received ids would silently truncate or -1-pad the compaction.
        torch._assert_async(valid.sum() == num_valid, RECEIVE_COUNTS_DISAGREE)
        valid_idx = torch.nonzero_static(valid, size=num_valid).squeeze(1)
        flat_experts = flat_experts[valid_idx]
    order = torch.argsort(flat_experts, stable=True)
    sorted_expert_ids = flat_experts[order]
    sorted_slots = valid_idx[order]
    sorted_token_idx = sorted_slots // top_k
    # unique_consecutive(return_counts=True) would size its output from the run count.
    offs = torch.cumsum(sync_free_bincount(sorted_expert_ids, num_local_experts, dtype=torch.long), 0).to(torch.int32)
    inv_map = build_inv_map(sorted_token_idx, n_rows, top_k)
    dest = torch.full((experts.numel(),), sorted_slots.numel(), dtype=torch.long, device=experts.device)
    dest.scatter_(0, sorted_slots, torch.arange(sorted_slots.numel(), device=experts.device))
    return RoutingSortPlan(sorted_token_idx, sorted_expert_ids, offs, inv_map, sorted_slots, dest)


def build_routing_sort_plan(
    experts: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> RoutingSortPlan:
    """Each local expert's slots in slot order, ids outside ``[0, num_local_experts)`` (DeepEP's ``-1``) dropped,
    ``offs`` the int32 group ends. ``counts[e]`` is the host-side slot count of expert ``e``, None when every id is
    local; a size that disagrees with the ids trips a device-side assert. On CUDA nothing is read back and the kernels
    take only unspecialized launch scalars, so one compile serves every receive, where the torch argsort picks kernels
    by slot count. A per-sort copy of the counts would stage through a pinned host block and grow the pinned pool. Both
    paths return the same integers in the same order."""
    if counts is not None and len(counts) != num_local_experts:
        raise ValueError(f"{len(counts)} receive counts for {num_local_experts} local experts")
    if experts.is_cuda:
        return _counting_sort(experts, num_local_experts, counts)
    return _argsort_routing(experts, num_local_experts, counts)


def sort_routing_by_expert(
    experts: torch.Tensor, weights: torch.Tensor, num_local_experts: int, counts: tuple[int, ...] | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return sorted token indices, live weights, expert IDs, group ends, and the inverse token map."""
    plan = build_routing_sort_plan(experts, num_local_experts, counts)
    return plan.token_indices, plan.permute_weights(weights), plan.expert_ids, plan.offsets, plan.inv_map


def warm_route_sort_kernels(top_k: int, num_local_experts: int, device: torch.device) -> None:
    """Sort one synthetic receive forward and backward with grad enabled; one call covers every receive size, with
    counts or without. The ids and weights carry the dtypes the expert compute is handed: int64 (DeepEP's
    ``topk_idx_t``, the routers' top-k) and fp32 (DeepEP's, and every family's routing casts to it)."""
    experts = torch.zeros((1, top_k), dtype=torch.long, device=device)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device, requires_grad=True)
    counts = (top_k,) + (0,) * (num_local_experts - 1)
    sorted_weights = sort_routing_by_expert(experts, weights, num_local_experts, counts)[1]
    torch.autograd.grad(sorted_weights.sum(), weights)
