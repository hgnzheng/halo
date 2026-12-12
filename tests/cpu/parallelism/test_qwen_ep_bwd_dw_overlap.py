#!/usr/bin/env python
"""Checkpoint replay and reverse-combine scheduling for Qwen's BF16 expert banks."""

from __future__ import annotations

import gc
import weakref
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.callbacks import gradient_checkpointing_plan as planner
from halo.distributed.expert_parallel.deepep import dispatcher as dispatcher_module
from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend, _LegacyBackend
from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from halo.distributed.expert_parallel.moe_layer import backward_overlap, compute
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels import fused_glu, moe_fused_tail
from halo.kernels.fused_glu import GluCombine
from halo.models import gradient_checkpointing_plan as policies
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope, scoped_checkpoint_func
from tests.common.parallelism import single_process_ep_config

HIDDEN, INTERMEDIATE, LOCAL_EXPERTS = 8, 16, 3
MIXED_ROUTES = [[0, 2], [4, 2], [0, 4], [3, 4]]
REMOTE_ROUTES = [[3, 4], [5, 6]]


class _Completion:
    def __init__(self, log, outputs, combined):
        self.log, self.outputs, self.combined = log, outputs, combined

    def current_stream_wait(self):
        self.log.append("wait")
        for output, value in zip(self.outputs, self.combined, strict=True):
            output.copy_(value)


class _LocalRankBackend(DeepEPBackend):
    """Keep a rank's local routes, permute the receive rows and invert the permutation on combine."""

    def __init__(self, dispatcher, log, *, supports_async):
        super().__init__(dispatcher)
        self.log = log
        self.supports_async = supports_async

    @property
    def supports_async_dispatch_backward(self):
        return self.supports_async

    def ensure(self, num_tokens, num_topk, *, deterministic):
        pass

    def dispatch_forward(self, x, topk_idx, topk_weights):
        self.log.append("dispatch")
        local = (topk_idx >= 0) & (topk_idx < LOCAL_EXPERTS)
        rows = local.any(dim=-1).nonzero(as_tuple=True)[0].flip(0)
        recv_idx = topk_idx.masked_fill(~local, -1).index_select(0, rows)
        recv_weights = topk_weights.masked_fill(~local, 0).index_select(0, rows)
        counts = torch.bincount(recv_idx[recv_idx >= 0], minlength=LOCAL_EXPERTS)
        self.handle = SimpleNamespace(rows=rows, num_sent=x.shape[0], top_k=topk_idx.shape[1])
        return x.index_select(0, rows), recv_idx, recv_weights, self.handle, tuple(counts.tolist())

    def combine_forward(self, x, topk_weights, handle):
        self.log.append("combine")
        return self._restore_rows(x, handle)

    def combine_backward(self, grad_combined_x, handle):
        self.log.append("cached_dispatch")
        assert handle is self.handle
        return grad_combined_x.index_select(0, handle.rows)

    def dispatch_backward(self, grad_recv_x, grad_recv_topk_weights, handle):
        self.log.append("reverse_combine")
        return self._reverse_combine(grad_recv_x, grad_recv_topk_weights, handle)

    def dispatch_backward_async(self, grad_recv_x, grad_recv_topk_weights, handle):
        self.log.append("reverse_combine_async")
        combined = self._reverse_combine(grad_recv_x, grad_recv_topk_weights, handle)
        outputs = tuple(torch.full_like(value, float("nan")) for value in combined)
        return (*outputs, _Completion(self.log, outputs, combined))

    def _restore_rows(self, tensor, handle):
        assert handle is self.handle
        return tensor.new_zeros((handle.num_sent, tensor.shape[1])).index_copy_(0, handle.rows, tensor)

    def _reverse_combine(self, grad_x, grad_weights, handle):
        assert grad_x.is_contiguous()
        if grad_weights is None:
            assert grad_x.shape[0] == 0
            grad_weights = grad_x.new_empty((0, handle.top_k), dtype=torch.float32)
        assert grad_weights.dtype is torch.float32 and grad_weights.is_contiguous()
        return self._restore_rows(grad_x, handle), self._restore_rows(grad_weights, handle)


def _cpu_grouped_mm(log, full_rows, fail_dw):
    def grouped_mm(a, b, *, offs):
        ends = offs.tolist()
        groups = list(zip([0, *ends[:-1]], ends, strict=True))
        if b.ndim == 3:
            if b.shape[-2:] == (HIDDEN, INTERMEDIATE):
                log.append("dX_down")
            if b.shape[-2:] == (2 * INTERMEDIATE, HIDDEN):
                log.append("dX_gate_up")
            return torch.cat([a[start:end] @ b[i] for i, (start, end) in enumerate(groups)])
        log.append("dW_gate_up" if a.shape[0] == HIDDEN else "dW_down")
        assert a.shape[1] == b.shape[0] == ends[-1] == full_rows
        assert a.dtype == b.dtype == torch.bfloat16
        if fail_dw:
            raise RuntimeError("mock dW failure")
        return torch.stack([a[:, start:end] @ b[start:end] for start, end in groups])

    return grouped_mm


def _cpu_glu_forward(gate, up, combine):
    assert combine == GluCombine.silu()
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def _cpu_glu_backward(gate, up, grad_out, dgate, dup, combine):
    with torch.enable_grad():
        gate = gate.detach().float().requires_grad_()
        up = up.detach().float().requires_grad_()
        grad_gate, grad_up = torch.autograd.grad(_cpu_glu_forward(gate, up, combine), (gate, up), grad_out.float())
    dgate.copy_(grad_gate)
    dup.copy_(grad_up)


class _TrackedSlot(dict):
    def __init__(self, name, pops):
        super().__init__()
        self.name = name
        self.pops = pops

    def pop(self, key, *default):
        self.pops.append((self.name, key))
        return super().pop(key, *default)


@pytest.fixture
def replay_pops(monkeypatch):
    pops = []
    original_slot = RecomputeScope.slot

    def slot(scope, owner, name):
        entry = original_slot(scope, owner, name)
        if scope.is_recompute or name not in {"expert_weight_casts", "moe_sort_plan", "ep_bwd_dw_overlap"}:
            return entry
        entries = scope._slots[id(owner), name]
        entries[-1] = _TrackedSlot(name, pops)
        return entries[-1]

    monkeypatch.setattr(RecomputeScope, "slot", slot)
    return pops


def _checkpointed_layer(
    monkeypatch,
    ids,
    log,
    *,
    supports_async=True,
    use_reentrant=True,
    fail_dw=False,
    run_checkpoint=None,
    seed=503,
    local_experts=LOCAL_EXPERTS,
):
    rng = torch.Generator().manual_seed(seed)
    config = single_process_ep_config(local_experts, fp32_experts=True, experts_fsdp_managed=False)
    layer = EPQwen3_5MoELayer.__new__(EPQwen3_5MoELayer)
    layer._init_ep_state(config, HIDDEN)
    layer.gate_up_proj = torch.nn.Parameter(torch.randn(local_experts, HIDDEN, 2 * INTERMEDIATE, generator=rng) * 0.25)
    layer.down_proj = torch.nn.Parameter(torch.randn(local_experts, INTERMEDIATE, HIDDEN, generator=rng) * 0.25)
    layer._fused_glu_mul = GluCombine.silu()
    layer.ep_size = 8
    layer._use_grouped_mm = layer._expert_kernels_warmed = True
    layer.dispatcher._noop = False
    layer.dispatcher.backend = _LocalRankBackend(layer.dispatcher, log, supports_async=supports_async)
    monkeypatch.setattr(dispatcher_module, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(F, "grouped_mm", _cpu_grouped_mm(log, int((ids < local_experts).sum()), fail_dw))
    monkeypatch.setattr(fused_glu, "_glu_forward", _cpu_glu_forward)
    monkeypatch.setattr(fused_glu, "_glu_backward", _cpu_glu_backward)
    monkeypatch.setattr(moe_fused_tail, "_glu_forward", _cpu_glu_forward)
    monkeypatch.setattr(moe_fused_tail, "_glu_backward", _cpu_glu_backward)
    monkeypatch.setattr(GluCombine, "packed", lambda self, packed: fused_glu._FusedPackedGLU.apply(packed, self))
    monkeypatch.setattr(layer, "_can_use_fused_packed_moe_tail", lambda _: True)
    monkeypatch.setattr(compute, "_cast_budget", lambda _: 1 << 30)

    banks = (layer.gate_up_proj, layer.down_proj)
    leaf_dtypes = [[], []]
    for param, dtypes in zip(banks, leaf_dtypes, strict=True):
        param.grad_dtype = torch.bfloat16

        def record_grad(grad, dtypes=dtypes):
            dtypes.append(grad.dtype)

        param.register_hook(record_grad)

    casts = []
    native_cast = layer._cast_expert_weight

    def cast(weight_attr, out_dtype):
        result = native_cast(weight_attr, out_dtype)
        casts.append((weight_attr, result.data_ptr(), type(result.grad_fn).__name__))
        return result

    monkeypatch.setattr(layer, "_cast_expert_weight", cast)
    hidden = torch.randn((ids.shape[0], HIDDEN), generator=rng, dtype=torch.bfloat16).requires_grad_()
    # BF16 forces a conversion of the FP32 transport gradient after completion.
    routing = torch.rand(ids.shape, generator=rng, dtype=torch.bfloat16).requires_grad_()
    grad_out = torch.randn(hidden.shape, generator=rng, dtype=hidden.dtype)
    replay_refs = []
    recomputed = []

    def routed(tokens, gates):
        scope = active_recompute_scope()
        result = layer._dispatch_compute_combine(tokens, ids, gates, tokens.dtype)
        if scope.is_recompute:
            recomputed.append(result.detach().clone())
        else:
            for slot in scope._slots.get((id(layer), "expert_weight_casts"), ()):
                replay_refs.extend(weakref.ref(entry) for entry in slot.values())
            for slot in scope._slots.get((id(layer), "moe_sort_plan"), ()):
                replay_refs.append(weakref.ref(slot["plan"].token_indices))
        return result

    checkpointed = scoped_checkpoint_func(partial(checkpoint, use_reentrant=use_reentrant))
    if run_checkpoint is None:
        output = checkpointed(routed, hidden, routing)
    else:
        output = run_checkpoint(layer, checkpointed, routed, hidden, routing, grad_out)
    return SimpleNamespace(
        output=output,
        grad_out=grad_out,
        inputs=(hidden, routing, *banks),
        casts=casts,
        leaf_dtypes=leaf_dtypes,
        replay_refs=replay_refs,
        recomputed=recomputed,
    )


@pytest.mark.parametrize("routes", [MIXED_ROUTES, REMOTE_ROUTES], ids=["mixed", "empty_receive"])
@pytest.mark.parametrize("small_tail", [False, True], ids=["split", "fused"])
def test_checkpointed_overlap_matches_serial_and_consumes_slots_once(monkeypatch, replay_pops, routes, small_tail):
    ids = torch.tensor(routes)
    empty = routes == REMOTE_ROUTES
    monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "1")
    monkeypatch.setenv("HALO_OPT_REPLAY_MOE_SORT", "1")
    monkeypatch.setenv("HALO_OPT_SMALL_MOE_TAIL", str(int(small_tail)))
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", "160000000")
    results = []

    for overlap in (False, True):
        replay_pops.clear()
        log = []
        with monkeypatch.context() as m:
            m.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", str(int(overlap)))
            run = _checkpointed_layer(m, ids, log)
            assert log == ["dispatch", "combine"]
            assert len(run.replay_refs) == (0 if empty else 3)
            assert all(ref() is not None for ref in run.replay_refs)
            run.output.backward(run.grad_out)
            log.append("backward_return")

        prefix = ["dispatch", "combine", "cached_dispatch"]
        if overlap:
            dx = [] if empty else ["dX_down", "dX_gate_up"]
            dw = [] if empty else ["dW_down", "dW_gate_up"]
            assert log == [*prefix, *dx, "reverse_combine_async", *dw, "wait", "backward_return"]
        else:
            gemms = [] if empty else ["dX_down", "dW_down", "dX_gate_up", "dW_gate_up"]
            assert log == [*prefix, *gemms, "reverse_combine", "backward_return"]

        assert len(run.recomputed) == 1
        assert torch.equal(run.recomputed[0], run.output)
        expected_pops = [("ep_bwd_dw_overlap", "reentrant")] if overlap else []
        if not empty:
            expected_pops += [
                ("moe_sort_plan", "plan"),
                ("expert_weight_casts", "gate_up_proj"),
                ("expert_weight_casts", "down_proj"),
            ]
            assert len(run.casts) == 4
            for original, recomputed in zip(run.casts[:2], run.casts[2:], strict=True):
                assert original[:2] == recomputed[:2]
                assert recomputed[2] == "_ReuseCastWeightFnBackward"
        assert replay_pops == expected_pops
        assert all(ref() is None for ref in run.replay_refs)
        assert run.leaf_dtypes == ([[], []] if empty else [[torch.bfloat16], [torch.bfloat16]])
        results.append((run.output.detach(), *(tensor.grad for tensor in run.inputs)))

    for name, want, got in zip(("output", "hidden", "routing", "gate_up", "down"), *results, strict=True):
        if empty and name in ("gate_up", "down"):
            assert want is got is None
        else:
            assert got.shape == want.shape and got.dtype == want.dtype, name
            assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8)), name
            if not empty:
                assert got.count_nonzero() > 0, name


def test_abandoned_checkpoint_releases_casts_and_sort_plan(monkeypatch, replay_pops):
    monkeypatch.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", "1")
    monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "1")
    monkeypatch.setenv("HALO_OPT_REPLAY_MOE_SORT", "1")
    log = []
    run = _checkpointed_layer(monkeypatch, torch.tensor(MIXED_ROUTES), log)
    assert len(run.replay_refs) == 3
    assert all(ref() is not None for ref in run.replay_refs)
    del run.output
    gc.collect()
    assert all(ref() is None for ref in run.replay_refs)
    assert log == ["dispatch", "combine"]
    assert replay_pops == []


@pytest.mark.parametrize(("reentrant", "async_supported"), [(False, True), (True, False)])
def test_ineligible_checkpoint_or_backend_stays_serial(monkeypatch, reentrant, async_supported):
    monkeypatch.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", "1")
    monkeypatch.setenv("HALO_OPT_SMALL_MOE_TAIL", "0")
    log = []
    run = _checkpointed_layer(
        monkeypatch, torch.tensor(MIXED_ROUTES), log, supports_async=async_supported, use_reentrant=reentrant
    )
    run.output.backward(run.grad_out)
    assert log == [
        "dispatch",
        "combine",
        "cached_dispatch",
        "dX_down",
        "dW_down",
        "dX_gate_up",
        "dW_gate_up",
        "reverse_combine",
    ]


def test_reverse_combine_waits_if_weight_gradient_fails(monkeypatch):
    monkeypatch.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", "1")
    log = []
    run = _checkpointed_layer(monkeypatch, torch.tensor(MIXED_ROUTES), log, fail_dw=True)
    with pytest.raises(RuntimeError, match="mock dW failure"):
        run.output.backward(run.grad_out)
    assert log == [
        "dispatch",
        "combine",
        "cached_dispatch",
        "dX_down",
        "dX_gate_up",
        "reverse_combine_async",
        "dW_down",
        "wait",
    ]


@pytest.mark.parametrize(
    ("num_tokens", "reverse_combine"),
    [
        (1024, "reverse_combine_async"),
        (2048, "reverse_combine_async"),
        (4096, "reverse_combine_async"),
        (8191, "reverse_combine_async"),
        (8192, "reverse_combine"),
        (8193, "reverse_combine"),
    ],
)
def test_overlap_token_limit(monkeypatch, num_tokens, reverse_combine):
    monkeypatch.setattr("halo.distributed.expert_parallel.moe_layer.layer.EXPERT_CHECKPOINT_INPUT_BUDGET", 8192 * HIDDEN * 2)
    monkeypatch.delenv("HALO_OPT_EP_BWD_DW_OVERLAP", raising=False)
    monkeypatch.setenv("HALO_OPT_SMALL_MOE_TAIL", "0")
    ids = torch.tensor(MIXED_ROUTES).repeat((num_tokens + len(MIXED_ROUTES) - 1) // len(MIXED_ROUTES), 1)
    log = []
    run = _checkpointed_layer(monkeypatch, ids[:num_tokens], log)
    run.output.backward(run.grad_out)
    assert [call for call in log if call.startswith("reverse_combine")] == [reverse_combine]


def test_overlap_is_on_by_default_and_rank_uniform(monkeypatch):
    monkeypatch.delenv("HALO_OPT_EP_BWD_DW_OVERLAP", raising=False)
    assert rank_uniform_settings()["HALO_OPT_EP_BWD_DW_OVERLAP"] is True
    monkeypatch.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", "0")
    assert rank_uniform_settings()["HALO_OPT_EP_BWD_DW_OVERLAP"] is False


def test_legacy_async_combine_captures_the_producer_and_returns_the_completion():
    calls = []
    producer, completion, dispatch_handle = object(), object(), object()
    x, weights = torch.ones(2, HIDDEN), torch.ones(2, 2)

    class Buffer:
        def capture(self):
            calls.append("capture")
            return producer

        def dispatch(self, tokens, handle, *, previous_event=None, async_finish=False):
            calls.append("dispatch")
            assert handle is dispatch_handle and previous_event is producer and async_finish
            return tokens, None, None, None, None, completion

        def combine(self, tokens, handle, *, topk_weights=None, previous_event=None, async_finish=False):
            calls.append("combine")
            assert handle is dispatch_handle and previous_event is producer and async_finish
            return tokens, topk_weights, completion

    backend = _LegacyBackend(SimpleNamespace())
    backend._arena = SimpleNamespace(buffer=Buffer())
    assert backend.supports_async_dispatch_backward
    grad_x, grad_weights, done_event = backend.dispatch_backward_async(x, weights, dispatch_handle)
    assert grad_x is x and grad_weights is weights and done_event is completion
    dispatched, ready = backend.combine_backward_async(x, dispatch_handle)
    assert dispatched is x and ready is completion
    assert calls == ["capture", "combine", "capture", "dispatch"]

    class OlderBuffer(Buffer):
        def combine(self, tokens, handle, *, topk_weights=None):
            return tokens, topk_weights, None

    backend._arena = SimpleNamespace(buffer=OlderBuffer())
    assert not backend.supports_async_dispatch_backward
    grad_x, grad_weights = backend.dispatch_backward(x, weights, dispatch_handle)
    assert grad_x is x and grad_weights is weights


@pytest.mark.parametrize("threshold", ["1", "1000000"])
def test_serial_gate_replay_uses_one_projection_and_preserves_gradients(monkeypatch, threshold):
    monkeypatch.setattr("halo.distributed.expert_parallel.moe_layer.layer.EXPERT_CHECKPOINT_INPUT_BUDGET", 1)
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", threshold)
    ids = torch.tensor(MIXED_ROUTES)
    price = int((ids < LOCAL_EXPERTS).sum()) * 2 * INTERMEDIATE * 2

    def run(cap, expected):
        log = []

        def forward(layer, checkpointed, routed, hidden, routing, grad_out):
            layer._halo_gate_byte_cap = cap
            product = F.grouped_mm

            def count(a, b, *, offs):
                if b.ndim == 3 and b.shape[-2:] == (HIDDEN, 2 * INTERMEDIATE):
                    log.append("gate_up")
                return product(a, b, offs=offs)

            monkeypatch.setattr(F, "grouped_mm", count)
            return checkpointed(routed, hidden, routing)

        step = _checkpointed_layer(monkeypatch, ids, log, run_checkpoint=forward)
        step.output.backward(step.grad_out)
        assert log.count("gate_up") == expected
        assert log.count("dispatch") == log.count("combine") == log.count("reverse_combine") == 1
        return step.output, *(p.grad for p in step.inputs)

    reference = run(0, 2)
    for actual in (run(price, 1), run(price - 1, 2)):
        assert all(torch.equal(x, y) for x, y in zip(reference, actual, strict=True))


def test_step_two_prices_gate_and_step_three_consumes_it(monkeypatch, tmp_path):
    """Real reentrant EP forward/replay over three steps; the CPU fixture supplies the backend and allocator readings."""
    monkeypatch.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", "1")
    monkeypatch.setenv("HALO_OPT_REPLAY_MOE_SORT", "1")
    # The pricing step uses the serial expert path; this CPU backend exercises
    # SAC with the small tail. The large-tail VJP has its own projection-count test.
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", "160000000")
    monkeypatch.setenv("HALO_OPT_SMALL_MOE_TAIL", "0")
    monkeypatch.setenv("HALO_OPT_EP_SKIP_REPLAY_GATHER", "1")
    reads = []
    take = backward_overlap.take_gate_up

    def read_gate(owner, offsets):
        saved = take(owner, offsets)
        reads.append(saved is not None)
        return saved

    monkeypatch.setattr(backward_overlap, "take_gate_up", read_gate)
    memory = SimpleNamespace(allocated=4096)
    reader = planner.MemoryReader(
        allocated=lambda: memory.allocated,
        peak=lambda: 20000,
        reserved_peak=lambda: 20000,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )
    context = SimpleNamespace(
        fixed_length_rows=True,
        num_layers=1,
        fingerprint={"ep_gate_sac": True, "ep_activation_fraction": 1.0, "ep_tail_planning": True},
    )
    callback = planner.GradientCheckpointingPlanCallback(context, total_device_bytes=24096, reader=reader)
    args = SimpleNamespace(output_dir=str(tmp_path))
    ids = torch.tensor(MIXED_ROUTES)

    def three_steps(layer, checkpointed, routed, hidden, routing, grad_out):
        decoder = torch.nn.Module()
        decoder.mlp = layer
        decoder._gradient_checkpointing_func = checkpointed
        decoder.gradient_checkpointing = True
        monkeypatch.setattr(planner, "plan_layers", lambda model: [decoder])
        monkeypatch.setattr(policies, "plan_layers", lambda model: [decoder])

        def body(x, gates):
            if active_recompute_scope().is_recompute:
                memory.allocated += 10000
            return routed(x, gates)

        snapshots = []
        for step in (1, 2, 3):
            state = SimpleNamespace(global_step=step - 1)
            memory.allocated = 4096
            callback.on_step_begin(args, state, None, model=decoder)
            assert decoder.gradient_checkpointing
            output = decoder._gradient_checkpointing_func(body, hidden, routing)
            output.backward(grad_out)
            callback.on_pre_optimizer_step(args, state, None)
            state.global_step += 1
            callback.on_step_end(args, state, None, model=decoder)
            params = (hidden, routing, layer.gate_up_proj, layer.down_proj)
            snapshots.append([p.grad.clone() for p in params])
            for p in params:
                p.grad = None
            if step == 1:
                assert callback.plan is None and reads == [False]
            if step == 2:
                live = int((ids < LOCAL_EXPERTS).sum()) * (2 * INTERMEDIATE) * hidden.element_size()
                assert callback.plan.every_n_layers == 1
                assert callback.plan.gate_byte_caps == [(live * 5 + 3) // 4]
                assert layer._halo_gate_byte_cap == callback.plan.gate_byte_caps[0]
                assert reads == [False]  # the pricing step replayed eagerly
        assert reads == [False, True]
        for first, priced, retained in zip(*snapshots, strict=True):
            assert torch.equal(first, priced) and torch.equal(first, retained)
        return output

    _checkpointed_layer(monkeypatch, ids, [], run_checkpoint=three_steps)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
