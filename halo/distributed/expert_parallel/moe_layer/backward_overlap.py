"""Compute Gemma expert weight gradients during the legacy DeepEP reverse combine."""

from contextlib import nullcontext
from functools import cache

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.env import env_flag, env_str
from halo.kernels.cuda_nvrtc.experts import permute
from halo.kernels.fused_glu import _glu_backward, _glu_forward
from halo.kernels.gemma4_perf import ledger, profile_span
from halo.kernels.gemma4_ragged_wgrad import ragged_wgrad
from halo.kernels.gemma4_retention import plan_retention
from halo.kernels.grouped_mm import grouped_product
from halo.kernels.lowp.gemma4_expert_fp8 import (
    dispatch_operand,
    expert_fp8_mm,
    pack_received,
    packed_geglu_fp8,
    restore_rows,
)
from halo.kernels.moe_fused_tail import expert_output_admission
from halo.kernels.moe_permute import gather_reduce_rows, packed_route_grads, weighted_unpermute_grads
from halo.kernels.moe_route_sort import route_slots
from halo.models.gradient_checkpointing import active_recompute_scope

# The benchmark opts into per-phase NVTX ranges by setting the performance directory.
_span = profile_span if ledger is not None else nullcontext


@cache
@torch.no_grad()
def warm_routes(device, hidden):
    """Warm FP32 routing-weight loads and reductions on the packed BF16 path."""
    x = torch.zeros((16, hidden), device=device, dtype=torch.bfloat16)
    weights = x.new_ones(16, dtype=torch.float32)
    ids = torch.arange(16, device=device)
    gather_reduce_rows(x, ids.view(2, 8), weights)
    weighted_unpermute_grads(x, x, weights, ids)


def _project(ctx, x, weight, ends, *, dgrad=False):
    if ctx.fp8:
        return expert_fp8_mm(x, weight, ends, ctx.layout, ctx.fp8_backend, dgrad=dgrad)
    return grouped_product(x, weight.transpose(1, 2) if dgrad else weight, offs=ends)


def _wgrad(ctx, x, dy, ends):
    if ctx.ragged_dw:
        return ragged_wgrad(x, dy, ends, fp8=ctx.fp8_dw)
    return grouped_product(x.T, dy, offs=ends)


@cache
def _weight_stream(device):
    return torch.cuda.Stream(device=device)


def _early_down_weight_grad(ctx, act, de, ends):
    """Submit dW as soon as both inputs are ready, independently of dX and reverse dispatch."""
    current = torch.cuda.current_stream(act.device)
    stream = _weight_stream(act.device)
    stream.wait_stream(current)
    # The dispatch or input-gradient launch can fail before the join.
    for operand in (act, de, ends):
        operand.record_stream(stream)
    with torch.cuda.stream(stream), _span("down_dw"):
        result = _wgrad(ctx, act, de, ends)
    result.record_stream(current)
    return result, stream


_warmed = set()


@torch.no_grad()
def warm_native(owner, device):
    """Compile the packed path outside the interval between DeepEP collectives."""
    static = bool(getattr(owner, "_gemma_static_tokens", 0))
    low = env_flag("HALO_OPT_GEMMA4_FP8_WGRAD")
    up, down = owner.gate_up_proj, owner.down_proj
    key = device, up.dtype, up.shape, down.shape, static, low
    if key in _warmed:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm Gemma expert kernels eagerly before capture")
    e, width, hidden = down.shape
    if e != 16 or width != 704 or hidden != 2816:
        raise ValueError("Native Gemma FP8 requires 16 local 704-wide experts and 2816 input features")
    tokens = torch.zeros((256, hidden), dtype=torch.bfloat16, device=device)
    ids = torch.arange(e, device=device).view(2, 8).repeat(128, 1)
    weights = torch.ones_like(ids, dtype=torch.float32)
    idx, sw, groups, ends, inverse, _ = route_slots(
        ids, weights, e, (128,) * e, alignment=128, capacity=ids.numel() if static else None
    )
    pair, layout = pack_received(dispatch_operand(tokens), idx, groups)
    gu = expert_fp8_mm(pair, up, ends, layout, "deepgemm")
    act = packed_geglu_fp8(gu)
    y = expert_fp8_mm(act, down, ends, layout, "deepgemm")
    dy = gather_reduce_rows(y, inverse, sw)
    de, _ = packed_route_grads(dy, y, sw, idx)
    da = expert_fp8_mm(de, down, ends, layout, "deepgemm", dgrad=True)
    halves = gu.chunk(2, dim=-1)
    activation = torch.empty_like(da, memory_format=torch.contiguous_format)
    _glu_backward(*halves, da, *halves, owner._fused_glu_mul, act=activation)
    dx = expert_fp8_mm(gu, up, ends, layout, "deepgemm", dgrad=True)
    gather_reduce_rows(dx, inverse)
    x = restore_rows(*pair)
    if env_flag("HALO_OPT_GEMMA4_RAGGED_DW", True):
        ragged_wgrad(activation, de, ends, fp8=low)
        ragged_wgrad(x, gu, ends, fp8=low)
    _warmed.add(key)


def expert_retention(rows, width, intermediate, native, budget, allocated, reserved):
    """Return whether to rebuild packed inputs and whether to regenerate the down projection."""
    per_layer, limit = budget
    # The input scale occupies four bytes per 128 E4M3 values. Gate/up and down outputs are BF16.
    x_bytes = width + width // 128 * 4 if native else width * 2
    packed = rows * (x_bytes + 4 * intermediate)
    complete = packed + rows * width * 2
    # Reserve transient space for the head and reduce-scatter, including fragmented allocator segments.
    room = min(per_layer, limit - allocated - limit // 10)
    if reserved > limit - limit // 32:
        room = min(room, packed)
    return packed > room, complete > room


@torch.no_grad()
def warm_bf16_wgrad(device, hidden, intermediate):
    """Load both weight-gradient kernels before the first DeepEP collective."""
    key = device, hidden, intermediate, "bf16_dw"
    if key in _warmed:
        return
    ends = torch.ones(1, device=device, dtype=torch.int32)
    for k, n in ((intermediate, hidden), (hidden, 2 * intermediate)):
        x = torch.zeros((1, k), dtype=torch.bfloat16, device=device)
        dy = torch.zeros((1, n), dtype=torch.bfloat16, device=device)
        ragged_wgrad(x, dy, ends)
    _warmed.add(key)


@torch.no_grad()
def warm_packed_routes(device, hidden, experts):
    ids = torch.arange(8, device=device).view(1, 8)
    weights = torch.ones_like(ids, dtype=torch.float32)
    slots, sw, *_ = route_slots(ids, weights, experts, (1,) * 8 + (0,) * (experts - 8), packed=True)
    grad = torch.zeros((1, hidden), dtype=torch.bfloat16, device=device)
    packed_route_grads(grad, grad.index_select(0, slots >> 3), sw, slots)


class GemmaExpertBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, experts, weights, up_weight, down_weight, owner, ephemeral=False):
        dispatcher = owner.dispatcher
        ctx.fp8 = getattr(dispatcher, "hopper_ep", True) and env_flag(
            "HALO_OPT_GEMMA4_EXPERT_FP8", env_flag("HALO_GEMMA4_FP8")
        )
        ctx.fp8_backend = env_str("HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND", "deepgemm")
        ctx.native = ctx.fp8 and ctx.fp8_backend == "deepgemm"
        static = ctx.native and bool(getattr(owner, "_gemma_static_tokens", 0))
        if ctx.native and not static and hidden.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Capturing FP8 dispatch requires HALO_OPT_GEMMA4_STATIC_EP and uniform rank shapes")
        with _span("ep_dispatch"):
            if ctx.native:
                if owner._fused_glu_mul.activation != 1:
                    raise ValueError("Gemma FP8 dispatch requires tanh GeGLU")
                rx, ids, rw, handle, counts = dispatcher.dispatch_fp8(
                    hidden, experts, weights, owner=owner, static=static
                )
            else:
                rx, ids, rw, handle, counts = dispatcher.dispatch(hidden, experts, weights, owner=owner)
        ctx.backend, ctx.handle = dispatcher.backend, handle
        ctx.rw_shape = rw.shape
        ctx.empty = ids.shape[0] == 0
        ctx.activation = owner._fused_glu_mul
        capacity = None
        if static:
            # No count readback. Worst case is all received tokens visiting eight local experts
            # plus at most 127 padding rows per local expert.
            capacity = ids.numel() + 128 * owner.experts_per_rank
        else:
            counts = owner._require_recv_counts(counts)
            if ctx.native and any(n < 0 or n % 128 for n in counts):
                raise ValueError("DeepEP did not return aligned expert counts")
        assignments = capacity if static else sum(counts)
        ctx.ragged_dw = env_flag("HALO_OPT_GEMMA4_RAGGED_DW", True) and hidden.is_cuda
        ctx.fp8_dw = ctx.fp8 and env_flag("HALO_OPT_GEMMA4_FP8_WGRAD")
        ctx.layout = None
        ctx.packed = ctx.native or (ids.shape[1] == 8 and hasattr(owner, "_gemma_activation_budget"))
        ctx.early_dw = (
            ctx.packed
            and ctx.ragged_dw
            and not ctx.fp8
            and env_flag("HALO_OPT_GEMMA4_EARLY_DW", True)
            and not torch.cuda.is_current_stream_capturing()
        )
        scope = active_recompute_scope()
        slot = scope.slot(owner, "save_expert_output") if scope is not None else {}
        # A non-reentrant checkpoint must save exactly the same tensors on replay.
        # A rank-wide plan already budgets the packed tensors. Only claim an
        # optional lease when the trainer has not installed such a plan.
        retain_act = False
        ctx.regather = False
        if (
            not ctx.fp8
            and not hasattr(owner, "_gemma_activation_budget")
            and env_flag("HALO_OPT_GEMMA4_RETENTION", True)
            and not env_str("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", "").strip()
        ):
            if "retention" not in slot:
                size = assignments * hidden.element_size()
                slot["retention"] = plan_retention(
                    hidden.device, hidden.shape[0], size * hidden.shape[1], size * down_weight.shape[1]
                )
            keep, retain_act, lease = slot["retention"]
            slot["admission"] = False, not keep, lease
            ctx.regather = not keep and ids.shape[0] < assignments
        if "admission" not in slot:
            budget = getattr(owner, "_gemma_activation_budget", None)
            if budget is not None:
                allocated = torch.cuda.memory_allocated(hidden.device)
                reserved = torch.cuda.memory_reserved(hidden.device)
                width, intermediate = hidden.shape[1], down_weight.shape[1]
                rebuild, discard = expert_retention(
                    assignments, width, intermediate, ctx.native, budget, allocated, reserved
                )
                # Keeping the BF16 GeGLU output lets the down weight gradient
                # start before the down input gradient. Charge it to unused rows.
                slot["keep_act"] = (
                    ctx.early_dw
                    and not discard
                    and assignments * (4 * width + 6 * intermediate)
                    <= min(budget[0], budget[1] - allocated - budget[1] // 10)
                )
                slot["admission"] = rebuild, discard, None
            else:
                slot["admission"] = (
                    False,
                    *expert_output_admission(assignments * hidden.shape[1], hidden.element_size(), hidden.shape[0]),
                )
        ctx.rebuild, discard, ctx._expert_output_lease = slot["admission"]
        probe = getattr(owner, "_gemma_suffix_probe", None)
        if probe is not None and not ephemeral:
            probe(assignments, ctx.rebuild, discard)
        retain_act = slot.get("keep_act", retain_act) and not ephemeral
        ctx.counts = getattr(owner, "_gemma_counts", None)
        if ctx.counts is not None:
            ctx.counts["expert_forward"] += 1
            ctx.counts["checkpoint_forward"] += int(ephemeral)
            ctx.counts["repack"] += int(ctx.rebuild and not ephemeral)
            ctx.counts["recompute_down"] += int(discard and not ephemeral)
            ctx.counts["kept_activation"] += int(retain_act)
        if ledger is not None:
            ledger.experts.append(
                {
                    "received_rows": ids.shape[0],
                    "assignments": None if ctx.native else assignments,
                    "aligned_capacity": assignments if ctx.native else None,
                    "recompute": bool(assignments) and discard,
                    "repack": ctx.rebuild,
                    "overlap": True,
                    "early_down_dw": ctx.early_dw,
                    "fp8_backend": ctx.fp8_backend if ctx.fp8 else None,
                    "wgrad": "fp8" if ctx.fp8_dw else ("ragged_bf16" if ctx.ragged_dw else "grouped_bf16"),
                }
            )
        if ctx.empty:
            with _span("ep_combine"):
                empty = hidden.new_empty((0, hidden.shape[1])) if ctx.native else rx
                return dispatcher.combine(empty, rw, handle, owner=owner)

        with _span("route_sort"):
            sx = None
            if ctx.native:
                idx, sw, group, ends, inverse, slots = route_slots(
                    ids, rw, owner.experts_per_rank, counts, alignment=128, capacity=capacity
                )
                (x, sx), ctx.layout = pack_received(rx, idx, group)
            else:
                plan = (
                    None
                    if ctx.fp8
                    else permute(rx, ids, rw, owner.experts_per_rank, counts, packed=ctx.packed, fp=not ctx.packed)
                )
                if plan is None:
                    idx, sw, _, ends, inverse, slots = route_slots(
                        ids, rw, owner.experts_per_rank, counts, packed=ctx.packed
                    )
                    x = rx.index_select(0, idx >> 3 if ctx.packed else idx)
                else:
                    x, idx, sw, _, ends, inverse, slots = plan
                    del plan
                if ctx.fp8:
                    sw = sw.to(hidden.dtype)
        if ephemeral or not (ctx.rebuild or ctx.regather):
            del rx  # A checkpoint's dispatch slot still owns the receive until replay.
        if x.shape[0]:
            with _span("gate_up"):
                gu = _project(ctx, (x, sx) if ctx.native else x, up_weight, ends)
            with _span("glu"):
                if ctx.native:
                    act = packed_geglu_fp8(gu, scratch=(x, sx) if ephemeral or ctx.rebuild else None)
                else:
                    act = _glu_forward(*gu.chunk(2, dim=-1), ctx.activation)
            if ephemeral or ctx.rebuild:
                # Release packed rows before the largest output allocation. FP8 act
                # owns its scratch views until the projection finishes.
                del x, sx, gu
            with _span("down"):
                y = _project(ctx, act, down_weight, ends)
            saved_act = act if retain_act else None
            del act
        else:
            saved_act = None
            gu = None
            y = hidden.new_empty(x.shape) if ctx.native else x
        if not ephemeral:
            # Under skew the receive is bounded by eight copies per token, unlike sorted assignments.
            # Repack its original bytes locally. No extra communication or second FP8 rounding.
            if ctx.rebuild:
                x, sx = rx if ctx.native else (rx, None)
                gu = None
            ctx.save_for_backward(
                rx if ctx.regather else x,
                sx,
                up_weight,
                down_weight,
                gu,
                None if discard else y,
                sw,
                idx,
                ends,
                inverse,
                slots,
                group if ctx.native and ctx.rebuild else None,
                saved_act,
            )
        with _span("weighted_unpermute"):
            output = gather_reduce_rows(y, inverse, sw)
        del y
        with _span("ep_combine"):
            return dispatcher.combine(output, rw, handle, owner=owner)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        with _span("ep_combine_backward"):
            dy = ctx.backend.combine_backward(grad.contiguous(), ctx.handle)
        if ctx.empty:
            # Preserve absent expert gradients when this rank receives no tokens.
            with _span("ep_dispatch_backward"):
                dx, dr, done = ctx.backend.dispatch_backward_async(
                    dy, dy.new_zeros(ctx.rw_shape, dtype=torch.float32), ctx.handle
                )
                done.current_stream_wait()
            return dx, None, dr, None, None, None
        x, sx, up, down, gu, y, sw, idx, ends, inverse, slots, group, saved_act = ctx.saved_tensors
        ctx.maybe_clear_saved_tensors()
        if ctx.regather:
            x = x.index_select(0, idx)
        if ctx.rebuild and idx.numel():
            with _span("expert_repack"):
                if ctx.native:
                    (x, sx), ctx.layout = pack_received((x, sx), idx, group)
                else:
                    x = x.index_select(0, idx >> 3 if ctx.packed else idx)
                gu = _project(ctx, (x, sx) if ctx.native else x, up, ends)
        weight_stream = None
        if idx.numel():
            halves = gu.chunk(2, dim=-1)
            reuse = not torch._C._autograd._get_current_graph_task_keep_graph()
            recompute = y is None
            if recompute:
                with _span("expert_output_recompute"):
                    act = _glu_forward(*halves, ctx.activation)
                    y = _project(ctx, act, down, ends)
                emit_act = None
            elif saved_act is not None:
                act, emit_act = saved_act, None
            else:
                # Reuse the activation evaluated for the GLU derivative. The dW
                # GEMM needs a contiguous BF16 operand, including for strided halves.
                act = torch.empty(halves[0].shape, device=gu.device, dtype=gu.dtype)
                emit_act = act
            with _span("expert_input_grad"):
                with _span("route_backward"):
                    if ctx.packed:
                        # Only the BF16 down projection built in this backward owns a fresh output.
                        private = recompute and reuse and not ctx.fp8 and ctx._expert_output_lease is None
                        de, ds = packed_route_grads(dy, y, sw, idx, reuse_output=private)
                    else:
                        de, ds = weighted_unpermute_grads(dy, y, sw, idx)
                del y
                early = ctx.early_dw and not torch.cuda.is_current_stream_capturing()
                if early and emit_act is None:
                    ddown, weight_stream = _early_down_weight_grad(ctx, act, de, ends)
                with _span("down_dx"):
                    da = _project(ctx, de, down, ends, dgrad=True)
                # Each thread reads its gate/up pair before replacing it with the two derivatives.
                dg = gu if reuse else torch.empty_like(gu)
                with _span("glu_backward"):
                    _glu_backward(*halves, da, *dg.chunk(2, dim=-1), ctx.activation, act=emit_act)
                del da, gu, halves
                if early:
                    if weight_stream is None:
                        ddown, weight_stream = _early_down_weight_grad(ctx, act, de, ends)
                    if ctx.counts is not None:
                        ctx.counts["early_down_dw"] += 1
                    del act, de
                with _span("gate_up_dx"):
                    dsorted = _project(ctx, dg, up, ends, dgrad=True)
                with _span("route_backward"):
                    recv_dx = gather_reduce_rows(dsorted, inverse)
                    recv_dr = ds if ctx.packed else F.pad(ds.float(), (0, 1)).gather(0, slots).view(ctx.rw_shape)
                del dsorted, ds
        else:
            recv_dx = torch.zeros_like(dy)
            recv_dr = dy.new_zeros(ctx.rw_shape, dtype=torch.float32)
        with _span("ep_dispatch_backward"):
            dx, dr, done = ctx.backend.dispatch_backward_async(recv_dx, recv_dr, ctx.handle)
        try:
            with _span("expert_weight_grad"):
                if idx.numel():
                    if weight_stream is None:
                        with _span("down_dw"):
                            ddown = _wgrad(ctx, act, de, ends)
                    with _span("gate_up_dw"):
                        if ctx.native:
                            x = restore_rows(x, sx)
                        dup = _wgrad(ctx, x, dg, ends)
                else:
                    dup, ddown = torch.zeros_like(up), torch.zeros_like(down)
        finally:
            with _span("ep_dispatch_wait"):
                done.current_stream_wait()
                if weight_stream is not None:
                    torch.cuda.current_stream(grad.device).wait_stream(weight_stream)
        return dx, None, dr, dup, ddown, None
