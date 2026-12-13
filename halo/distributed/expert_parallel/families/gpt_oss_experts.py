"""GPT-OSS projections and their backward schedule over DeepEP's own routing layout."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.cuda_nvrtc.experts import permute
from halo.kernels.fused_glu import _glu_backward, _glu_forward, _gptoss_launch, _shares_storage
from halo.kernels.grouped_mm import grouped_product
from halo.kernels.lowp.deepgemm import ensure_contiguous_alignment
from halo.kernels.lowp.routed_fp8 import Received, fp8_down, fp8_gate_up, pack_rows, unpack_rows
from halo.kernels.moe_permute import gather_reduce_rows, weighted_unpermute_grads
from halo.kernels.moe_route_sort import route_slots
from halo.models.gradient_checkpointing import active_recompute_scope


def _routes(owner, ids, weights, received):
    wire = isinstance(received, Received)
    counts = owner._require_recv_counts(received.counts if wire else received)
    alignment = 128 if owner._fp8_moe or wire else 1
    if owner._fp8_moe and not wire:
        counts = tuple((n + 127) // 128 * 128 for n in counts)
    return route_slots(ids, weights, owner.experts_per_rank, counts, alignment=alignment)


def _projections(owner, x, idx, groups, ends, received, gate, up, down, bg, bu):
    counts = None if isinstance(received, Received) or owner._fp8_moe else received
    fp8_ids = groups.int() if owner._fp8_moe else None
    if up is None:
        gu = grouped_product(x, gate, offs=ends, counts=counts)
        if gu.dtype == torch.bfloat16:
            act = _gptoss_launch(gu, None, owner._gptoss_glu, (bg, None, groups))
        else:
            biases = {"gate_bias": bg[:, ::2].contiguous(), "up_bias": bg[:, 1::2].contiguous(), "expert_ids": groups}
            act = _glu_forward(gu[:, ::2].contiguous(), gu[:, 1::2].contiguous(), owner._gptoss_glu, biases=biases)
        y = grouped_product(act, down, offs=ends, counts=counts)
        return gu, None, y
    if owner._fp8_moe:
        g, u = fp8_gate_up(x, gate, up, ends, fp8_ids, idx, received)
    else:
        g = grouped_product(x, gate, offs=ends, counts=counts)
        u = grouped_product(x, up, offs=ends, counts=counts)
    if g.dtype == torch.bfloat16:
        act = _gptoss_launch(g, u, owner._gptoss_glu, (bg, bu, groups))
    else:
        biases = {"gate_bias": bg, "up_bias": bu, "expert_ids": groups}
        act = _glu_forward(g, u, owner._gptoss_glu, biases=biases)
    y = fp8_down(act, down, fp8_ids) if owner._fp8_moe else grouped_product(act, down, offs=ends, counts=counts)
    return g, u, y


def _activation_backward(g, u, da, combine, bg, bu, groups, *, inplace=False):
    # Interleaved fused gate_up passes u=None; separate projections pass both halves.
    if u is None:
        if g.dtype == torch.bfloat16:
            width = g.size(1) // 2
            reuse_da = (
                inplace
                and da.is_contiguous()
                and da.dtype == g.dtype
                and da.shape == (g.size(0), width)
                and not _shares_storage(da, g, bg, groups)
            )
            act = da if reuse_da else g.new_empty((g.size(0), width))
            dgu, _ = _gptoss_launch(g, None, combine, (bg, None, groups), da, activation=act, inplace=inplace)
            return dgu, None, act
        gh, uh = g[:, ::2].contiguous(), g[:, 1::2].contiguous()
        dg, du, act = torch.empty_like(gh), torch.empty_like(uh), torch.empty_like(gh)
        _glu_backward(
            gh,
            uh,
            da,
            dg,
            du,
            combine,
            biases={
                "gate_bias": bg[:, ::2].contiguous(),
                "up_bias": bg[:, 1::2].contiguous(),
                "expert_ids": groups,
                "act_ptr": act,
            },
        )
        return torch.stack((dg, du), dim=-1).flatten(-2), None, act
    if g.dtype == torch.bfloat16:
        reuse_da = (
            inplace
            and da.is_contiguous()
            and da.dtype == g.dtype
            and da.shape == g.shape
            and not _shares_storage(da, g, u, bg, bu, groups)
        )
        act = da if reuse_da else g.new_empty(g.shape)
        dg, du = _gptoss_launch(g, u, combine, (bg, bu, groups), da, activation=act, inplace=inplace)
        return dg, du, act
    dg = torch.empty_like(g, memory_format=torch.contiguous_format)
    du, act = torch.empty_like(dg), torch.empty_like(dg)
    _glu_backward(
        g,
        u,
        da,
        dg,
        du,
        combine,
        biases={"gate_bias": bg, "up_bias": bu, "expert_ids": groups, "act_ptr": act},
    )
    return dg, du, act


def _route_grads(recv, y, sw, idx, bias, groups, shape):
    # idx holds flattened transport slots. Preserve the BF16 gate gradient
    # rounding before returning FP32 to the reverse dispatch.
    tokens = idx // shape[1]
    dy, ds = weighted_unpermute_grads(recv, y, sw, tokens, bias=bias, groups=groups)
    weights = recv.new_zeros(shape, dtype=torch.float32)
    weights.view(-1).scatter_(0, idx, ds.float())
    return dy, weights


def _parameter_grads(x, act, dg, du, dy, groups, ends, counts):
    # For two 2D operands, offs partitions the reduction dimension by expert without padding to the largest.
    ddown = grouped_product(act.T, dy, offs=ends, counts=counts)
    dgate = grouped_product(x.T, dg, offs=ends, counts=counts)
    dup = None if du is None else grouped_product(x.T, du, offs=ends, counts=counts)
    hot = (torch.arange(ends.numel(), device=groups.device)[:, None] == groups).to(dg.dtype)
    return dgate, dup, ddown, hot @ dg, None if du is None else hot @ du, hot @ dy


class GptOssExperts(torch.autograd.Function):
    """Launch the reverse combine after dX and router gradients, then compute the six parameter gradients."""

    @staticmethod
    def forward(ctx, hidden, experts, weights, gate, up, down, bg, bu, bd, owner):
        dispatcher = owner.dispatcher
        with owner._perf("ep.dispatch"):
            rx, ids, rw, handle, received = dispatcher.dispatch(hidden, experts, weights, owner=owner)
        ctx.backend, ctx.handle = dispatcher.backend, handle
        ctx.combine = owner._gptoss_glu
        ctx.weight_shape = rw.shape
        ctx.empty = not len(rx)
        if ctx.empty:
            return dispatcher.combine(rx, rw, handle, owner=owner)

        with owner._perf("ep.expert_compute"):
            plan = None
            if not owner._fp8_moe and not isinstance(received, Received):
                plan = permute(
                    rx, ids, rw, owner.experts_per_rank, owner._require_recv_counts(received), packed=True
                )
            if plan is None:
                idx, sw, groups, ends, inverse, dest = _routes(owner, ids, rw, received)
                sw = sw.to(hidden.dtype)
                x = rx.index_select(0, idx)
            else:
                x, idx, sw, groups, ends, inverse, _ = plan
                dest = None
            scope = active_recompute_scope()
            replay = scope is not None and scope.is_recompute
            ctx.counts = None if isinstance(received, Received) or owner._fp8_moe else received
            ctx.replay_owner = (
                owner
                if scope is not None and ctx.counts is not None and hasattr(ctx.backend, "combine_backward_async")
                else None
            )
            # Replay returns the cached combine. Rebuild its local projections once the gradient receive is in flight.
            g = u = y = None
            if not replay or ctx.replay_owner is None:
                g, u, y = _projections(owner, x, idx, groups, ends, received, gate, up, down, bg, bu)
            output = rx if replay else gather_reduce_rows(y, inverse, sw, bias=bd, groups=groups)
            if ctx.replay_owner is not None:
                # Save the same slots on both passes of a non-reentrant checkpoint.
                g = u = y = None
            ctx.save_for_backward(x, gate, up, down, bg, bu, bd, g, u, y, idx, sw, groups, ends, inverse, dest)
        with owner._perf("ep.combine"):
            return dispatcher.combine(output, rw, handle, owner=owner)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if ctx.empty:
            recv = ctx.backend.combine_backward(grad.contiguous(), ctx.handle)
            # A rank with no incoming tokens still sends both gradients back to every peer.
            dx, dr, done = ctx.backend.dispatch_backward_async(
                recv, recv.new_zeros(ctx.weight_shape, dtype=torch.float32), ctx.handle
            )
            done.current_stream_wait()
            return dx, None, dr, *([None] * 7)

        x, gate, up, down, bg, bu, bd, g, u, y, idx, sw, groups, ends, inverse, dest = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        saved_cleared = False
        try:
            _ = ctx.saved_tensors
        except RuntimeError:
            saved_cleared = True
        counts = ctx.counts
        if ctx.replay_owner is None:
            recv = ctx.backend.combine_backward(grad.contiguous(), ctx.handle)
        else:
            recv, pending = ctx.backend.combine_backward_async(grad.contiguous(), ctx.handle)
            try:
                g, u, y = _projections(ctx.replay_owner, x, idx, groups, ends, counts, gate, up, down, bg, bu)
            finally:
                pending.current_stream_wait()
        if dest is None:
            dy, recv_w = _route_grads(recv, y, sw, idx, bd, groups, ctx.weight_shape)
        else:
            dy, ds = weighted_unpermute_grads(recv, y, sw, idx, bias=bd, groups=groups)
            recv_w = F.pad(ds.float(), (0, 1)).gather(0, dest).view(ctx.weight_shape)
        del recv, y
        da = grouped_product(dy, down.mT, offs=ends, counts=counts)
        inplace = ctx.replay_owner is not None or saved_cleared
        dg, du, act = _activation_backward(g, u, da, ctx.combine, bg, bu, groups, inplace=inplace)
        del g, u, da
        dx_sorted = grouped_product(dg, gate.mT, offs=ends, counts=counts)
        if du is not None:
            dx_sorted.add_(grouped_product(du, up.mT, offs=ends, counts=counts))
        recv_x = gather_reduce_rows(dx_sorted, inverse)
        del dx_sorted
        dx, dr, done = ctx.backend.dispatch_backward_async(recv_x, recv_w, ctx.handle)
        try:
            gradients = _parameter_grads(x, act, dg, du, dy, groups, ends, counts)
        finally:
            done.current_stream_wait()
        return dx, None, dr, *gradients, None


@torch.no_grad()
def warm_gpt_oss_experts(owner, device, hidden):
    """Compile the backward's activation output and any optional transport or FP8 casts before the first dispatch."""
    count = owner.experts_per_rank
    x = torch.zeros((count, hidden), device=device, dtype=torch.bfloat16)
    received = (count,) * count
    if owner._fp8_dispatch:
        data, scales = pack_rows(x)
        x = unpack_rows((data, scales), hidden)
        received = Received((128,) * count, data, scales)
    if owner._fp8_moe:
        ensure_contiguous_alignment()
    ids = torch.arange(count, device=device).expand(count, count).contiguous()
    weights = torch.zeros(ids.shape, device=device, dtype=torch.float32)
    idx, sw, groups, ends, inverse, _ = _routes(owner, ids, weights, received)
    if hasattr(owner, "gate_up_proj"):
        gate, up = owner.gate_up_proj, None
        bg, bu = owner.gate_up_proj_bias, None
    else:
        gate, up = owner.gate_proj_gmm, owner.up_proj_gmm
        bg, bu = owner.gate_proj_gmm_bias, owner.up_proj_gmm_bias
    g, u, y = _projections(
        owner,
        x.index_select(0, idx),
        idx,
        groups,
        ends,
        received,
        gate,
        up,
        owner.down_proj,
        bg,
        bu,
    )
    sw = sw.to(x.dtype)
    output = gather_reduce_rows(y, inverse, sw, bias=owner.down_proj_bias, groups=groups)
    weighted_unpermute_grads(output, y, sw, idx, bias=owner.down_proj_bias, groups=groups)
    _activation_backward(
        g, u, torch.zeros_like(y, memory_format=torch.contiguous_format), owner._gptoss_glu, bg, bu, groups, inplace=True
    )
