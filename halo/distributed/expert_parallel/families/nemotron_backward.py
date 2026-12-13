"""Lightning checkpoint replay and the two independent expert backward streams."""

from functools import cache

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.cuda_nvrtc.moe import gather_rows
from halo.kernels.ep8_fp8 import aligned_projection, gather_fp8, projection
from halo.kernels.grouped_mm import grouped_mm_grads, grouped_product
from halo.kernels.nemotron_activation import expert_activation, expert_activation_backward
from halo.kernels.nemotron_experts import permute_gates, ragged_dw, scatter_grads
from halo.kernels.nemotron_graph import timed


@cache
def _weight_stream(device):
    return torch.cuda.Stream(device=device)


def _project(x, w, ends, fp8, cacheable, transpose=False):
    if fp8:
        return projection(x, w, ends, transpose, cacheable)
    return grouped_product(x, w.transpose(1, 2) if transpose else w, offs=ends)


def _enqueue_dw(stream, current, x, dy, ends, live, *, scales=None, rows=None, relu2=False):
    # Wait only for this gradient's inputs. Later dX kernels remain independent.
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for tensor in (x, dy, ends, live, scales, rows):
            if tensor is not None:
                tensor.record_stream(stream)
        dw = ragged_dw(x, dy, ends, live, scales=scales, rows=rows, relu2=relu2)
    dw.record_stream(current)
    return dw


def _expert_forward(ctx, tokens, ordered, up, down, rows, ends, groups, activations):
    pre = activations.get("pre")
    if pre is None:
        if ctx.wire:
            pre = timed("up", aligned_projection, gather_fp8(tokens, rows), up, groups, ctx.cacheable)
        else:
            if ordered is None:
                ordered = activations.pop("ordered")
            pre = timed("up", _project, ordered, up, ends, ctx.fp8, ctx.cacheable)
            del ordered
    expert = activations.get("expert")
    if expert is None:
        if ctx.wire:
            expert = timed("down", aligned_projection, pre, down, groups, ctx.cacheable, relu2=True)
        else:
            expert = timed("down", _project, expert_activation(pre), down, ends, ctx.fp8, ctx.cacheable)
    return pre, expert


class NemotronReplay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, routing, up, down, received, backend, handle):
        tokens, weights, plan, cached, ctx.fp8, ctx.cacheable, activations = received
        ctx.backend, ctx.handle = backend, handle
        ctx.weights_shape = weights.shape
        ctx.routing_dtype = routing.dtype
        ctx.wire = isinstance(tokens, tuple)
        ctx.single_stream = activations.get("single_stream", False) and not ctx.wire
        ctx.local_only = activations.get("local_only", False)
        ctx.defer_up = False
        ctx.token_shape = tokens[0].shape if ctx.wire else tokens.shape
        ctx.active = plan is not None and plan.token_indices.numel() > 0
        if ctx.active:
            if ctx.wire:
                ordered, sf = tokens
                groups, live = plan.expert_ids, plan.live_ends
            else:
                if activations.get("ordered") is None:
                    activations["ordered"] = tokens.index_select(0, plan.token_indices)
                # Leave private rows in the slot for the up projection to consume exactly once.
                release = (
                    activations.pop("release_ordered", False)
                    and activations["ordered"].untyped_storage().data_ptr() != tokens.untyped_storage().data_ptr()
                )
                ordered = None if release else activations.pop("ordered")
                sf = groups = None
                live = plan.offsets
            scales = permute_gates(weights, plan)
            # Keep the compact receive under severe skew. Rebuild its expanded rows in backward.
            rebuild = plan.token_indices.numel() > 2 * routing.numel()
            ctx.defer_up = ctx.local_only and not rebuild and backend.supports_async_dispatch_backward
            pre, expert = _expert_forward(
                ctx, tokens, ordered, up, down, plan.token_indices, plan.offsets, groups, activations
            )
            if cached is None and activations.get("retain", 0) >= 2:
                activations["pre"] = pre.detach()
                if activations["retain"] >= 3:
                    activations["expert"] = expert.detach()
            ctx.save_for_backward(
                tokens if rebuild and not ctx.wire else ordered,
                scales,
                None if rebuild else pre,
                None if rebuild else expert,
                up,
                down,
                plan.offsets,
                plan.token_indices,
                plan.sorted_slots,
                plan.inv_map,
                sf,
                groups,
                live,
            )
        elif plan is not None:
            ctx.save_for_backward(up, down)
        if cached is None:
            local = gather_rows(expert, plan.inv_map, scales) if ctx.active else hidden.new_zeros(ctx.token_shape)
            if ctx.local_only:
                return local
            return backend.combine_forward(local.contiguous(), weights.float().contiguous(), handle)
        return cached

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        received = grad if ctx.local_only else ctx.backend.combine_backward(grad.contiguous(), ctx.handle)
        del grad
        side = current = None
        dup = ddown = None
        try:
            if ctx.active:
                ordered, gates, pre, expert, up, down, ends, rows, slots, inv, sf, groups, live = ctx.saved_tensors
                ctx.maybe_clear_saved_tensors()
                if pre is None:
                    tokens = (ordered, sf) if ctx.wire else ordered
                    if not ctx.wire:
                        ordered = tokens.index_select(0, rows)
                    pre, expert = _expert_forward(ctx, tokens, ordered, up, down, rows, ends, groups, {})
                de, rw = scatter_grads(received, expert, gates, rows, slots, ctx.weights_shape)
                del received, expert
                if not ctx.single_stream and de.is_cuda and torch.cuda.get_device_capability(de.device) == (9, 0):
                    current = torch.cuda.current_stream(de.device)
                    side = _weight_stream(de.device)
                    ddown = _enqueue_dw(side, current, pre, de, ends, live, relu2=True)
                if ctx.wire:
                    da = aligned_projection(de, down, groups, ctx.cacheable, True)
                else:
                    da = _project(de, down, ends, ctx.fp8, ctx.cacheable, True)
                dh, act = expert_activation_backward(pre, da, save_activation=side is None)
                del da, pre
                if ctx.single_stream:
                    # Long reductions saturate grouped GEMM. Release both down-projection
                    # operands before allocating the expanded input gradient on this stream.
                    _, ddown = grouped_mm_grads(act, down, de, ends, False, True)
                    del de, act
                if side is not None:
                    dup = _enqueue_dw(
                        side, current, ordered, dh, ends, live, scales=sf, rows=rows if ctx.wire else None
                    )
                if ctx.wire:
                    dx = gather_rows(aligned_projection(dh, up, groups, ctx.cacheable, True), inv)
                else:
                    dx = gather_rows(_project(dh, up, ends, ctx.fp8, ctx.cacheable, True), inv)
            else:
                dx = received.new_zeros(ctx.token_shape)
                rw = received.new_zeros(ctx.weights_shape, dtype=torch.float32)
            if ctx.active and ctx.single_stream and not ctx.defer_up:
                _, dup = grouped_mm_grads(ordered, up, dh, ends, False, True)
                del ordered, dh
            # Even an empty rank participates. Keep the send tensors alive through the wait.
            if ctx.defer_up or (not ctx.single_stream and ctx.backend.supports_async_dispatch_backward):
                grad_x, grad_routing, done = ctx.backend.dispatch_backward_async(dx, rw, ctx.handle)
            else:
                grad_x, grad_routing = ctx.backend.dispatch_backward(dx, rw, ctx.handle)
                done = None
            try:
                if ctx.active and side is None and dup is None:
                    if not ctx.single_stream:
                        _, ddown = grouped_mm_grads(act, down, de, ends, False, True)
                    _, dup = grouped_mm_grads(ordered, up, dh, ends, False, True)
                    del ordered, dh
                elif not ctx.active and ctx.token_shape[0]:
                    up, down = ctx.saved_tensors
                    dup, ddown = torch.zeros_like(up), torch.zeros_like(down)
            finally:
                if done is not None:
                    done.current_stream_wait()
        finally:
            if side is not None:
                current.wait_stream(side)
        return grad_x, grad_routing.to(ctx.routing_dtype), dup, ddown, None, None, None
