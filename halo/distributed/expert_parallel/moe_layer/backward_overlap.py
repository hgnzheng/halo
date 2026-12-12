"""Overlap the checkpointed expert weight gradients with DeepEP's reverse combine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.cuda_nvrtc.routing import gather_rows, gather_tokens
from halo.kernels.expert_shadow import expert_shadow
from halo.kernels.fp8_expert import dispatched_gate_up, packed_projection
from halo.kernels.fused_glu import packed_glu_backward, packed_glu_forward
from halo.kernels.grouped_mm import grouped_mm_grads, grouped_product, merge_expert_offsets
from halo.kernels.moe_chunk_merge import ExpertRows, expert_destinations, pack_operands
from halo.kernels.moe_fused_tail import moe_recompute_expert_out_elems
from halo.kernels.moe_permute import gather_reduce_rows, weighted_unpermute_grads
from halo.kernels.moe_route_sort import build_routing_sort_plan
from halo.kernels.moe_route_weights import route_weights
from halo.models.expert_gate_checkpointing import retain_gate_up, take_gate_up
from halo.models.gradient_checkpointing import active_recompute_scope


def _project(packed, x, weight, offsets, *, transpose=False):
    if packed and (not transpose or env_flag("HALO_OPT_HF_FP8_DX")):
        return packed_projection(x, weight, offsets, transpose=transpose)
    shadow = expert_shadow(weight) if not packed and weight.dtype == torch.float32 else None
    operand = weight.to(x.dtype) if shadow is None else shadow
    return grouped_product(x, operand.transpose(1, 2) if transpose else operand, offs=offsets)


class _OverlappedEPExpertBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, routing_weights, gate_up_weight, down_weight, received, owner, plan):
        recv_tokens, _, recv_weights, handle, _ = received
        ctx.dispatcher = owner.dispatcher
        ctx.packed = getattr(owner, "_hf_fp8_moe", False)
        ctx.handle = handle
        ctx.input_dtype = hidden.dtype
        ctx.routing_dtype = routing_weights.dtype
        ctx.recv_weights_shape = recv_weights.shape
        ctx.activation = owner._fused_glu_mul
        ctx.fp8_dispatch = isinstance(recv_tokens, tuple)
        ctx.empty_receive = recv_weights.shape[0] == 0

        if ctx.empty_receive:
            output = hidden.new_empty((0, hidden.shape[1]))
            if ctx.fp8_dispatch:
                ctx.save_for_backward(hidden)
        else:
            ctx.fused_weights = (
                hidden.is_cuda and hidden.dtype == torch.bfloat16 and recv_weights.dtype == torch.float32
                and env_flag("HALO_OPT_HF_ROUTE_WEIGHTS")
            )
            packed_rows = (
                gather_tokens(recv_tokens, plan.token_indices, recv_weights, plan.sorted_slots)
                if ctx.fused_weights and not ctx.fp8_dispatch else None
            )
            if packed_rows is not None:
                saved_tokens, sorted_weights = packed_rows
            elif ctx.fused_weights:
                sorted_weights = route_weights(
                    recv_weights, plan.sorted_slots, padding=plan.expert_ids if ctx.fp8_dispatch else None
                )
            else:
                sorted_weights = plan.permute_weights(recv_weights).to(hidden.dtype).contiguous()
            rows = plan.token_indices.numel()
            if ctx.fp8_dispatch:
                # Keep a single local BF16 copy until backward. The wire values lose bits needed for dW.
                saved_tokens = hidden
                if not ctx.fused_weights:
                    sorted_weights.masked_fill_(plan.expert_ids < 0, 0)
            elif packed_rows is None:
                saved_tokens = gather_rows(recv_tokens, plan.token_indices)
            recompute_output = rows * hidden.size(1) >= moe_recompute_expert_out_elems()
            recompute_act = recompute_output or env_flag("HALO_OPT_SMALL_MOE_TAIL")
            scope = active_recompute_scope()
            cached_combine = scope is not None and scope.is_recompute and env_flag("HALO_OPT_EP_SKIP_REPLAY_GATHER", True)
            if rows:
                gate_up = take_gate_up(owner, plan.offsets) if scope is not None and scope.is_recompute else None
                if gate_up is None:
                    if ctx.fp8_dispatch:
                        gate_up = dispatched_gate_up(recv_tokens, gate_up_weight, plan)
                        retain_gate_up(owner, plan.offsets, gate_up)
                    else:
                        gate_up = _project(ctx.packed, saved_tokens, gate_up_weight, plan.offsets)
                # The cached combine owns the output. On the large-tail policy backward
                # already reconstructs the activation and down projection for routing dW.
                act = expert_out = None
                if not (cached_combine and recompute_output):
                    act = packed_glu_forward(gate_up, ctx.activation)
                    expert_out = _project(ctx.packed, act, down_weight, plan.offsets).contiguous()
            else:
                gate_up = act = None
                expert_out = hidden.new_empty((0, hidden.size(1)))
            ctx.save_for_backward(
                saved_tokens,
                gate_up_weight,
                down_weight,
                gate_up,
                None if recompute_act else act,
                None if recompute_output else expert_out,
                sorted_weights,
                plan.token_indices,
                plan.offsets,
                plan.inv_map,
                plan.destinations,
            )
            if cached_combine:
                return ctx.dispatcher.get_recomputed_combine(owner=owner)
            output = gather_reduce_rows(expert_out, plan.inv_map, sorted_weights)
        return ctx.dispatcher.combine(output, recv_weights, handle, owner=owner)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        recv_grad = ctx.dispatcher.combine_backward(grad_output.contiguous(), ctx.handle).to(ctx.input_dtype)
        saved = ctx.saved_tensors
        if ctx.fp8_dispatch:
            # All ranks participate, even a rank that received no tokens. Overlap with the input gradients.
            send = saved[0].contiguous()
            original, ready = ctx.dispatcher.backend.combine_backward_async(send, ctx.handle)
        grad_gate_up_weight = grad_down_weight = None
        if ctx.empty_receive:
            recv_token_grad = recv_grad
            recv_weight_grad = recv_grad.new_empty(ctx.recv_weights_shape, dtype=torch.float32)
        else:
            (
                sorted_tokens,
                gate_up_weight,
                down_weight,
                gate_up,
                act,
                expert_out,
                sorted_weights,
                token_idx,
                offs,
                inv_map,
                destinations,
            ) = saved
            del saved
            ctx.maybe_clear_saved_tensors()
            if gate_up is None:
                recv_token_grad = torch.zeros_like(recv_grad)
                recv_weight_grad = recv_grad.new_zeros(ctx.recv_weights_shape, dtype=torch.float32)
            else:
                if act is None:
                    act = packed_glu_forward(gate_up, ctx.activation)
                if expert_out is None:
                    expert_out = _project(ctx.packed, act, down_weight, offs).contiguous()
                grad_expert, grad_sorted_weights = weighted_unpermute_grads(
                    recv_grad, expert_out, sorted_weights, token_idx, raw_weights=ctx.fused_weights
                )
                del expert_out, recv_grad
                grad_act = _project(ctx.packed, grad_expert.contiguous(), down_weight, offs, transpose=True)
                grad_gate_up = packed_glu_backward(gate_up, grad_act, ctx.activation)
                del gate_up, grad_act
                grad_sorted_tokens = _project(ctx.packed, grad_gate_up.contiguous(), gate_up_weight, offs, transpose=True)
                recv_token_grad = gather_reduce_rows(grad_sorted_tokens, inv_map)
                del grad_sorted_tokens
                if ctx.fused_weights:
                    recv_weight_grad = route_weights(grad_sorted_weights, destinations, backward=True)
                else:
                    recv_weight_grad = F.pad(grad_sorted_weights.float(), (0, 1)).gather(0, destinations)
                recv_weight_grad = recv_weight_grad.view(ctx.recv_weights_shape)

        if ctx.fp8_dispatch:
            ready.current_stream_wait()
        grad_hidden, grad_routing, done = ctx.dispatcher.dispatch_backward_async(
            recv_token_grad, recv_weight_grad, ctx.handle
        )
        try:
            if not ctx.empty_receive:
                if token_idx.numel():
                    _, grad_down_weight = grouped_mm_grads(act, down_weight, grad_expert, offs, False, True)
                    del act, grad_expert
                    if ctx.fp8_dispatch:
                        sorted_tokens = gather_rows(original, token_idx)
                    _, grad_gate_up_weight = grouped_mm_grads(
                        sorted_tokens, gate_up_weight, grad_gate_up, offs, False, True
                    )
                else:
                    grad_gate_up_weight = torch.zeros_like(gate_up_weight)
                    grad_down_weight = torch.zeros_like(down_weight)
        finally:
            done.current_stream_wait()
        if grad_gate_up_weight is not None and gate_up_weight.dtype == torch.float32:
            grad_gate_up_weight = grad_gate_up_weight.to(getattr(gate_up_weight, "grad_dtype", None) or gate_up_weight.dtype)
            grad_down_weight = grad_down_weight.to(getattr(down_weight, "grad_dtype", None) or down_weight.dtype)
        return (
            grad_hidden.to(ctx.input_dtype),
            grad_routing.to(ctx.routing_dtype),
            grad_gate_up_weight,
            grad_down_weight,
            None,
            None,
            None,
        )


def overlapped_ep_expert_block(hidden, routing_weights, gate_up_weight, down_weight, received, owner, plan):
    """Own reverse dispatch through the original token and routing inputs."""
    return _OverlappedEPExpertBlockFn.apply(
        hidden, routing_weights, gate_up_weight, down_weight, received, owner, plan
    )


@dataclass
class _WeightOperands:
    rows: ExpertRows
    down: tuple
    gate_up: tuple


class _ChunkState(NamedTuple):
    x: torch.Tensor
    gate_up: torch.Tensor
    act: torch.Tensor | None
    out: torch.Tensor | None
    weights: torch.Tensor
    tokens: torch.Tensor
    experts: torch.Tensor
    offsets: torch.Tensor
    inv_map: torch.Tensor
    destinations: torch.Tensor


def _project_chunk(received, counts, gate, down, activation, fused):
    tokens, ids, weights = received
    plan = build_routing_sort_plan(ids, len(counts), counts)
    packed_rows = gather_tokens(tokens, plan.token_indices, weights, plan.sorted_slots) if fused else None
    if packed_rows is not None:
        x, sorted_weights = packed_rows
    else:
        sorted_weights = (
            route_weights(weights, plan.sorted_slots) if fused else plan.permute_weights(weights).to(tokens.dtype)
        )
        x = gather_rows(tokens, plan.token_indices)
    gate_up = grouped_product(x, gate, offs=plan.offsets)
    act = packed_glu_forward(gate_up, activation)
    out = grouped_product(act, down, offs=plan.offsets).contiguous()
    return _ChunkState(
        x,
        gate_up,
        act,
        out,
        sorted_weights,
        plan.token_indices,
        plan.expert_ids,
        plan.offsets,
        plan.inv_map,
        plan.destinations,
    )


def _chunk_grads(ctx, index, saved, dy, gate, down):
    counts = ctx.counts[index]
    if not sum(counts):
        return torch.zeros_like(dy), dy.new_zeros((len(dy), ctx.top_k), dtype=torch.float32), None

    if ctx.direct:
        state = _ChunkState(*saved)
    else:
        state = _project_chunk(saved, counts, gate, down, ctx.activation, ctx.fused_weights)
    x, gate_up, act, out, weights, tokens, experts, offsets, inv_map, destinations = state
    del state
    saved.clear()
    if act is None:
        act = packed_glu_forward(gate_up, ctx.activation)
    if out is None:
        out = grouped_product(act, down, offs=offsets).contiguous()
    grad, dw = weighted_unpermute_grads(dy, out, weights, tokens, raw_weights=ctx.fused_weights)
    del out
    dact = grouped_product(grad, down.transpose(1, 2), offs=offsets)
    dg = packed_glu_backward(gate_up, dact, ctx.activation)
    del gate_up, dact
    dx = grouped_product(dg, gate.transpose(1, 2), offs=offsets)
    dx = gather_reduce_rows(dx, inv_map)
    if ctx.fused_weights:
        dr = route_weights(dw, destinations, backward=True)
    else:
        dr = F.pad(dw.float(), (0, 1)).gather(0, destinations)
    rows = ExpertRows(tokens, experts, offsets, ctx.handles[index][0])
    return dx, dr.view(len(dy), ctx.top_k), _WeightOperands(rows, (act, grad), (x, dg))


def _bank_grads(first, second, gate, down, rank):
    if first is None and second is None:
        return None, None
    if first is None or second is None:
        live = first or second
        offsets = live.rows.offsets
        act, grad = live.down
        x, dg = live.gate_up
    else:
        # Independent BF16 dW products would round twice. Restore the stable
        # unsplit reduction axis before either bank's single grouped product.
        dest = expert_destinations(first.rows, second.rows, rank)
        offsets = merge_expert_offsets(first.rows.offsets, second.rows.offsets)
        act, grad = pack_operands(first.down, second.down, dest)
        first.down = second.down = ()
    _, grad_down = grouped_mm_grads(act, down, grad, offsets, False, True)
    del act, grad
    if first is not None and second is not None:
        x, dg = pack_operands(first.gate_up, second.gate_up, dest)
        first.gate_up = second.gate_up = ()
    _, grad_gate = grouped_mm_grads(x, gate, dg, offsets, False, True)
    return grad_gate, grad_down


def _bf16_bank(weight):
    shadow = expert_shadow(weight)
    return weight.to(torch.bfloat16) if shadow is None else shadow


def _split_retention_delta(chunks, gate_width):
    """Extra bytes for direct _ChunkState storage over the two checkpoint receives."""
    # Counts are host metadata from dispatch. Match the projection choices in
    # _direct_frame without launching a projection or reading any device scalar.
    rows = sum(sum(c[4]) for c in chunks)
    x = chunks[0][0]
    width = x.size(1)
    large = rows * width >= moe_recompute_expert_out_elems()
    columns = width + gate_width + 1  # packed input, gate/up and sorted weights
    if not large:
        columns += width
        if not env_flag("HALO_OPT_SMALL_MOE_TAIL"):
            columns += gate_width // 2
    projected = rows * columns * x.element_size()
    # Per route: two int64 indices. Per slot: int64 inverse and int32
    # destination. The cumulative expert offsets are int32.
    maps = 16 * rows + sum(12 * c[1].numel() + 4 * len(c[4]) for c in chunks)
    received = sum(t.nbytes for c in chunks for t in c[:3])
    return max(0, projected + maps - received)


class _SplitEPExpertBlockFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, routing, gate, down, owner, frame):
        dispatcher = owner.dispatcher
        output, chunks, ctx.sends, states = frame
        ctx.top_k = routing.size(1)
        ctx.backend = dispatcher.backend
        ctx.rank = dispatcher.ep_config.dispatch_ep_rank
        ctx.handles = tuple(c[3] for c in chunks)
        ctx.counts = tuple(c[4] for c in chunks)
        ctx.activation = owner._fused_glu_mul
        ctx.routing_dtype = routing.dtype
        ctx.fused_weights = hidden.is_cuda and env_flag("HALO_OPT_HF_ROUTE_WEIGHTS")
        # Replay only the cached output. Recompute each half once its own dY is ready.
        ctx.direct = states is not None
        if not ctx.direct:
            states = [c[:3] for c in chunks]
            if hasattr(owner, "_halo_split_extra_bytes"):
                owner._halo_split_extra_bytes = _split_retention_delta(chunks, owner.gate_up_proj.size(-1))
        ctx.first_size = len(states[0])
        ctx.save_for_backward(gate, down, *states[0], *states[1])
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        gate, down, *saved = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        first_saved = saved[: ctx.first_size]
        del saved[: ctx.first_size]
        backend = ctx.backend
        a, b = dy.contiguous().split(ctx.sends)
        # The forward supplied a dummy row without routes for an empty send.
        if not len(a):
            a = a.new_zeros((1, a.size(1)))
        if not len(b):
            b = b.new_zeros((1, b.size(1)))
        ha, hb = ctx.handles
        da = backend.combine_backward(a, ha)
        db, ready = backend.combine_backward_async(b, hb)
        try:
            banks = (_bf16_bank(gate), _bf16_bank(down)) if gate is not None else (None, None)
            dx, dr, first = _chunk_grads(ctx, 0, first_saved, da, *banks)
            del first_saved, da
        finally:
            ready.current_stream_wait()
        xa, ra, done_a = backend.dispatch_backward_async(dx, dr, ha)
        try:
            del dx, dr
            dx, dr, second = _chunk_grads(ctx, 1, saved, db, *banks)
            del saved, db, banks
        finally:
            done_a.current_stream_wait()
        xb, rb, done_b = backend.dispatch_backward_async(dx, dr, hb)
        try:
            del dx, dr
            grad_gate, grad_down = _bank_grads(first, second, gate, down, ctx.rank)
        finally:
            done_b.current_stream_wait()
        if grad_gate is not None:
            grad_gate = grad_gate.to(getattr(gate, "grad_dtype", None) or gate.dtype)
            grad_down = grad_down.to(getattr(down, "grad_dtype", None) or down.dtype)
        n, m = ctx.sends
        dx = torch.cat((xa[:n], xb[:m]))
        dr = torch.cat((ra[:n], rb[:m])).to(ctx.routing_dtype)
        return dx, dr, grad_gate, grad_down, None, None


@torch.no_grad()
def _direct_frame(hidden, ids, routing, owner):
    states = []
    gate, down = _bf16_bank(owner.gate_up_proj), _bf16_bank(owner.down_proj)
    fused = hidden.is_cuda and env_flag("HALO_OPT_HF_ROUTE_WEIGHTS")

    def compute(received):
        if not sum(received[4]):
            states.append(())
            return torch.zeros_like(received[0])
        state = _project_chunk(received[:3], received[4], gate, down, owner._fused_glu_mul, fused)
        states.append(state)
        return gather_reduce_rows(state.out, state.inv_map, state.weights)

    output, chunks, sends = owner.dispatcher.exchange_two_chunks(hidden, ids, routing, compute)
    # Apply the original full-receive activation budget across both halves.
    large = sum(s.out.numel() for s in states if s) >= moe_recompute_expert_out_elems()
    if large or env_flag("HALO_OPT_SMALL_MOE_TAIL"):
        states = [s._replace(act=None, out=None if large else s.out) if s else s for s in states]
    return output, chunks, sends, states


def split_ep_expert_block(hidden, routing, owner, ids):
    """COLLECTIVE. Pipeline two input gradients, then reduce each bank once."""
    if ids is None:
        chunks, sends = owner.dispatcher.take_two_chunks(owner)
        output = owner.dispatcher.get_recomputed_combine(owner=owner)
        frame = output, chunks, sends, None
    else:
        frame = _direct_frame(hidden, ids, routing, owner)
        chunks = frame[1]
    # An idle rank still participates in both exchanges, but the optimizer must
    # not see either bank (even a zero gradient would trigger weight decay).
    banks = (owner.gate_up_proj, owner.down_proj) if any(len(c[0]) for c in chunks) else (None, None)
    return _SplitEPExpertBlockFn.apply(hidden, routing, *banks, owner, frame)
