"""Opt-in BF16 DeepEP low-latency transport for a retained Lightning layer on an IBGDA node."""

import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from halo.kernels.nemotron_wgrad import expert_wgrad

# Pad the payload to a supported width. Extra columns carry source identity and BF16
# routing weights, which the inference dispatch API does not otherwise send.
WIDTH = 4096
EXPERTS = 128
# Rows per source in each low-latency queue. Compute the memory charge from the packet layout.
CAPACITY = 1024
SLAB_BYTES = CAPACITY * EXPERTS * WIDTH * 2
MIN_QUEUE_DEPTH = 2 * (CAPACITY + 1)
# Double-buffered dispatch and combine plus sorted rows and backward scratch.
TRANSPORT_BYTES = 8 * SLAB_BYTES


def pack_source(x, experts, weights, rank):
    n, hidden = x.shape
    packet = F.pad(x, (0, WIDTH - hidden))
    row = torch.arange(n, device=x.device) + rank * CAPACITY
    packet[:, hidden] = row // 128
    packet[:, hidden + 1] = row % 128
    packet[:, hidden + 2 : hidden + 2 + EXPERTS].scatter_(1, experts.long(), weights.to(x.dtype))
    return packet


def sorted_receive(recv, counts, hidden, rank):
    # Forward and backward packets can arrive in different orders. Sort by
    # (local expert, source rank, source row) before matching the saved activations.
    banks, stride, width = recv.shape
    positions = torch.arange(stride, device=recv.device)
    bank, pos = torch.where(positions[None, :] < counts[:, None])
    slots = bank * stride + pos
    flat = recv.view(-1, width)
    ids = flat[slots, hidden].long() * 128 + flat[slots, hidden + 1].long()
    order = torch.argsort(bank * stride + ids)
    slots = slots[order]
    group = bank[order] + rank * banks
    weights = flat[slots, hidden + 2 + group]
    return flat.index_select(0, slots)[:, :hidden].contiguous(), slots, group, weights


def _dispatch(buffer, x, experts, weights, rank):
    if len(x):
        packet = pack_source(x, experts, weights, rank)
    else:
        # A peer may still send real rows in this round. Send one row with no destinations.
        packet = x.new_zeros((1, WIDTH))
        experts = experts.new_full((1, experts.size(1)), -1)
    recv, counts, handle, _, _ = buffer.low_latency_dispatch(packet, experts, CAPACITY, EXPERTS, use_fp8=False)
    ordered, slots, groups, scales = sorted_receive(recv, counts, x.size(1), rank)
    ends = counts.cumsum(0, dtype=torch.int32)
    return ordered, slots, groups, scales, ends, handle, recv.shape, experts


def _combine_input(x, slots, shape, groups=None, route_grad=None):
    # Only the first count[e] entries of each bank are visible to the combine kernel.
    out = x.new_empty(shape)
    values = F.pad(x, (0, shape[-1] - x.size(1)))
    if route_grad is not None:
        values[:, x.size(1) :].scatter_(1, groups[:, None], route_grad[:, None].to(x.dtype))
    out.view(-1, shape[-1]).index_copy_(0, slots, values)
    return out


class LowLatencyExperts(torch.autograd.Function):
    """Both collectives reduce with unit weights. Gate multiplication stays on the expert rank."""

    @staticmethod
    def forward(ctx, x, experts, weights, up, down, buffer, rank):
        ordered, slots, _, scales, ends, handle, shape, ids = _dispatch(buffer, x, experts, weights, rank)
        if len(ordered):
            relu = F.grouped_mm(ordered, up, offs=ends).relu_()
            y = F.grouped_mm(relu * relu, down, offs=ends)
        else:
            relu = x.new_empty((0, up.size(2)))
            y = ordered
        local = _combine_input(y * scales[:, None], slots, shape)
        result, _, _ = buffer.low_latency_combine(local, ids, weights.new_ones(ids.shape), handle)
        # Cap persistent saves under load skew. The ordering is stable across
        # forward and backward even if other ranks send a different row count.
        if len(ordered) > 2 * experts.numel():
            relu = y = None
        ctx.save_for_backward(ordered, relu, y, experts, weights, up, down)
        ctx.buffer, ctx.rank = buffer, rank
        return result[: len(x), : x.size(1)].clone(memory_format=torch.contiguous_format)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        ordered, relu, y, experts, weights, up, down = ctx.saved_tensors
        g, slots, group, scales, ends, handle, shape, ids = _dispatch(ctx.buffer, grad, experts, weights, ctx.rank)
        if relu is None:
            relu = F.grouped_mm(ordered, up, offs=ends).relu_()
            y = F.grouped_mm(relu * relu, down, offs=ends)
        route = (g.float() * y.float()).sum(1)
        de = g * scales[:, None]
        if len(g):
            dh = F.grouped_mm(de, down.transpose(1, 2), offs=ends) * (2 * relu)
            dx = F.grouped_mm(dh, up.transpose(1, 2), offs=ends)
        else:
            dx = g
        # A source token picks each expert at most once, so every gate derivative
        # has a distinct return column and survives the combine reduction.
        packet = _combine_input(dx, slots, shape, group, route)
        result, event, _ = ctx.buffer.low_latency_combine(
            packet, ids, weights.new_ones(ids.shape), handle, async_finish=True
        )
        try:
            dup = expert_wgrad(ordered, up, dh, ends) if len(g) else None
            ddown = expert_wgrad(relu, down, de, ends, square=True) if len(g) else None
        finally:
            event.current_stream_wait()
        result = result[: len(grad)]
        dw = result[:, grad.size(1) :].gather(1, experts.long()).to(weights.dtype)
        return result[:, : grad.size(1)].clone(memory_format=torch.contiguous_format), None, dw, dup, ddown, None, None


def low_latency_experts(x, experts, weights, up, down, buffer, rank, tokens):
    """Collective over EP ranks. Use the agreed token budget even when packing shortens a local batch."""
    if tokens <= 0 or len(x) > tokens:
        raise ValueError("Low-latency rows exceed the shared token budget")
    if tokens <= CAPACITY:
        return LowLatencyExperts.apply(x, experts, weights, up, down, buffer, rank)
    outputs = []
    for start in range(0, tokens, CAPACITY):
        rows = slice(start, start + CAPACITY)
        outputs.append(LowLatencyExperts.apply(x[rows], experts[rows], weights[rows], up, down, buffer, rank))
    return torch.cat(outputs)
