"""Gemma activation planning, rank consensus and scoped training under CPU autograd."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.distributed.expert_parallel.deepep import dispatcher as ep
from halo.distributed.expert_parallel.moe_layer.backward_overlap import expert_retention
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.model_loading.liger.fused_modules import _quack_gemma_shape
from halo.model_loading.liger.gemma4_flce import _gemma4_flce_chunk_mem_const
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.runtime.device_caps import Memory
from halo.trainers.parallelism import gemma4_activations as sac
from tests.common.ep_stubs import LoopbackBackend

GIB = 1 << 30


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize(
    "batch,length", [(1, 1024), (1, 2048), (1, 4096), (4, 1024), (2, 2048), (1, 8192), (1, 16384)]
)
def test_shape_budget(batch, length, fp8):
    plan = sac.activation_plan(batch, length, 70 * GIB, fp8=fp8)
    assert plan.projected_bytes <= 70 * GIB * 31 // 32
    assert 0 <= plan.retained <= 30
    assert (plan.retained == 30) == (length <= 4096)
    assert sac.activation_plan(batch, length, 69 * GIB, fp8=fp8).retained <= plan.retained
    if batch * length <= 4096:
        width = 2816
        rows = batch * length * 8 + (2048 if fp8 else 0)
        assert expert_retention(rows, width, 704, fp8, (plan.expert_bytes, 70 * GIB), 30 * GIB, 34 * GIB) == (
            False,
            False,
        )


@pytest.mark.parametrize("batch,length", [(1, 768), (1, 1536), (1, 3072), (1, 5120), (1, 6144), (5, 1024), (2, 2048)])
def test_workload_admission(batch, length):
    assert sac.DenseGraphPool.supports_shape((batch, length, 2816))
    plan = sac.activation_plan(batch, length, 70 * GIB)
    assert plan.projected_bytes <= 70 * GIB * 31 // 32
    assert plan.replay_ep
    if batch * length <= 5120:
        assert plan.retained == 30
        if batch * length * length <= 4096**2:
            assert plan.head_bytes == batch * length * 262144 * 2
    small = sac.activation_plan(batch, length, 45 * GIB)
    assert small.retained <= plan.retained
    assert small.projected_bytes <= 45 * GIB * 31 // 32 or not small.replay_ep


@pytest.mark.parametrize("fp8", [False, True])
def test_checkpoint_fallback_at_32768(fp8):
    plan = sac.activation_plan(1, 32768, 70 * GIB, fp8=fp8)
    assert not plan.replay_ep
    assert plan.retained == plan.expert_bytes == plan.head_bytes == 0
    assert plan.projected_bytes < 70 * GIB
    assert not sac.activation_plan(2, 11117, 50 * GIB, fp8=fp8).replay_ep


def test_unsafe_shape_and_static_mode():
    for fp8, length in ((True, 4096), (False, 1024)):
        assert not sac.activation_plan(1, length, 70 * GIB, fp8=fp8, static=True).static_tokens
    plan = sac.activation_plan(1, 2048, 70 * GIB, fp8=True, static=True)
    assert plan.projected_bytes < 70 * GIB and plan.static_tokens == 2048
    assert expert_retention(2048 * 64 + 2048, 2816, 704, True, (plan.expert_bytes, 70 * GIB), 0, 0) == (True, True)


@pytest.mark.parametrize("fp8", [True, False])
def test_expert_skew_or_pressure_never_spends_the_replay_reserve(fp8):
    plan = sac.activation_plan(1, 4096, 70 * GIB, fp8=fp8)
    budget = plan.expert_bytes, 70 * GIB
    assert expert_retention(32768, 2816, 704, fp8, budget, 50 * GIB, 69 * GIB) == (False, True)
    assert expert_retention(32768, 2816, 704, fp8, budget, 65 * GIB, 68 * GIB) == (True, True)
    assert expert_retention(262144, 2816, 704, fp8, budget, 0, 0) == (True, True)


class _Layer(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.experts = torch.nn.Linear(4, 4)
        self.calls = []
        self.dispatches = 0

    def forward(self, x):
        scope = active_recompute_scope()
        self.calls.append(None if scope is None else scope.is_recompute)
        slot = scope.slot(self, "dispatch") if scope else {}
        if "handle" not in slot:
            self.dispatches += 1
            slot["handle"] = self.dispatches
        return self.experts(x).sin() * slot["handle"]


@pytest.mark.parametrize("retained", [0, 1, 2, 3])
def test_reentrant_replay_gradient_and_restore(retained):
    layers = torch.nn.Sequential(*[_Layer() for _ in range(3)])
    x = torch.randn(3, 4, requires_grad=True)
    layers(x).sum().backward()
    expected = [p.grad.clone() for p in [x, *layers.parameters()]]
    for layer in layers:
        layer.calls.clear()
        layer.dispatches = 0
    x.grad = None
    layers.zero_grad()
    with sac.decoder_retention(layers, sac.ActivationPlan(retained, 0, 1), 70 * GIB):
        layers(x).sum().backward()
    for i, layer in enumerate(layers):
        assert layer.calls == ([False, True] if i < 3 - retained else [None])
        assert layer.dispatches == 1
        assert not layer.gradient_checkpointing
        assert not hasattr(layer, "_gradient_checkpointing_func")
        assert not hasattr(layer.experts, "_gemma_activation_budget")
    for p, ref in zip([x, *layers.parameters()], expected, strict=True):
        torch.testing.assert_close(p.grad, ref, atol=0, rtol=0)


@pytest.mark.parametrize("gib,cached", [(52, 0), (80, 11), (96, 20), (141, 30), (180, 30), (288, 30)])
def test_partial_exchange_replay(gib, cached):
    limit = gib * GIB * 9 // 10
    plan = sac.activation_plan(1, 32768, limit)
    assert 30 - plan.uncached_layers == cached
    if cached:
        assert plan.projected_bytes <= limit - limit // 32


def test_partial_replay_limits_after_optimizer_step(monkeypatch):
    layers = torch.nn.Sequential(*[_Layer() for _ in range(30)])
    plan = sac.activation_plan(1, 32768, 72 * GIB)
    trainer = SimpleNamespace(add_callback=Mock(), remove_callback=Mock())
    monkeypatch.setattr(sac, "memory_snapshot", lambda: SimpleNamespace(ceiling=72 * GIB))
    with sac.decoder_retention(layers, plan, 72 * GIB, trainer=trainer):
        callback = trainer.add_callback.call_args.args[0]
        assert all(layer._gradient_checkpointing_func is callback.rebuild for layer in layers)
        for peak, cached in ((60, 6), (55, 6), (70, 0), (50, 0)):
            monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda peak=peak: peak * GIB)
            callback.on_step_end(None, None, None)
            assert callback.cached == cached
            for i, layer in enumerate(layers):
                assert layer._gradient_checkpointing_func is (callback.rebuild if i < 30 - cached else callback.replay)
    trainer.remove_callback.assert_called_once_with(callback)
    assert not any(hasattr(layer, "_gradient_checkpointing_func") for layer in layers)


def test_uncached_exchange_rejects_non_reentrant_recompute():
    uncached = sac.scoped_checkpoint_func(sac.checkpoint, replay_ep=False)
    with pytest.raises(RuntimeError, match="reentrant checkpoint"):
        uncached(torch.sin, torch.ones(3, requires_grad=True), use_reentrant=False)
    assert active_recompute_scope() is None


def test_checkpoint_fallback_rebuilds_both_exchanges():
    log = []
    dispatcher = object.__new__(ep.DeepEPDispatcher)
    dispatcher._noop = dispatcher._live = False
    dispatcher.num_experts = 1
    dispatcher.backend = LoopbackBackend(dispatcher, log)

    class Exchange(GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.experts = torch.nn.Linear(4, 4)

        def forward(self, x):
            scope = active_recompute_scope()
            assert not scope.replay_ep
            assert scope.is_recompute == torch.is_grad_enabled()
            idx = torch.zeros((len(x), 1), dtype=torch.long)
            y, _, weights, handle, _ = dispatcher.dispatch(x, idx, x[:, :1], owner=self)
            out = dispatcher.combine(self.experts(y) * weights, weights, handle, owner=self)
            assert not scope._slots
            return out

    layer = Exchange()
    layer._gemma_counts = Counter()
    x = torch.randn(32768, 4, requires_grad=True)
    expected = layer.experts(x) * x[:, :1]
    expected_grads = torch.autograd.grad(expected.sum(), (x, *layer.parameters()))
    plan = sac.activation_plan(1, 32768, 70 * GIB)
    with (
        sac.decoder_retention([layer], plan, 70 * GIB),
        patch.object(ep, "deep_ep", return_value=SimpleNamespace(topk_idx_t=torch.long)),
    ):
        assert layer.gradient_checkpointing
        result = layer(x)
        result.sum().backward()
    dispatcher.destroy(free_buffer=False)
    assert layer._gemma_counts["dynamic_dispatch"] == 2 and layer._gemma_counts["dispatch_host_ns"] > 0
    assert [op for op, _, _ in log] == [
        "dispatch_forward",
        "combine_forward",
        "dispatch_forward",
        "combine_forward",
        "combine_backward",
        "dispatch_backward",
    ]
    assert [handle for _, _, handle in log] == ["handle0"] * 2 + ["handle2"] * 4
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    torch.testing.assert_close([p.grad for p in (x, *layer.parameters())], list(expected_grads), atol=0, rtol=0)
    assert not layer.gradient_checkpointing and not hasattr(layer.experts, "_gemma_activation_budget")


@pytest.mark.parametrize("length", [4096, 32768])
def test_rank_minimum_and_prior_limit_restored_after_failure(length):
    cfg = SimpleNamespace(
        hidden_size=2816,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        top_k_experts=8,
        num_experts=128,
        moe_intermediate_size=704,
    )
    layers = [
        SimpleNamespace(experts=SimpleNamespace(gate_up_proj=SimpleNamespace(requires_grad=True))) for _ in range(30)
    ]
    pool = sac.DenseGraphPool()
    layers[0].mlp = SimpleNamespace(_halo_graph_pool=pool)
    model = torch.nn.Module()
    model._halo_gemma4_flce_patched = True
    model.layers = layers
    model.config = SimpleNamespace(get_text_config=lambda: cfg)
    trainer = SimpleNamespace(
        add_callback=Mock(),
        remove_callback=Mock(),
        model=model,
        _ep_config=SimpleNamespace(
            ep_size=8, node_local=True, stage_world_size=8, expert_tp_size=1, use_grouped_gemm=True, fp32_experts=False
        ),
        _fsdp_wrapped=True,
        args=SimpleNamespace(gradient_accumulation_steps=1, max_length=length, per_device_train_batch_size=1),
    )
    rank_min = Mock(return_value=[55 * GIB, 1, length, -1, -length, length])
    with (
        patch.object(sac, "get_global_world_size", return_value=8),
        patch.object(sac, "rank_min", rank_min),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.mem_get_info", return_value=(60 * GIB, 80 * GIB)),
        patch("torch.cuda.memory_reserved", return_value=16 * GIB),
        patch("torch.cuda.memory_stats", return_value={}),
        patch("torch.cuda.memory.get_per_process_memory_fraction", return_value=0.9),
        patch("torch.cuda.memory.set_per_process_memory_fraction") as cap,
        pytest.raises(RuntimeError, match="interrupted"),
        sac.gemma_activation_budget(trainer),
    ):
        assert sac.capacity_scope.fixed_tokens == length
        assert pool.capture_ceiling == 55 * GIB * 15 // 16
        if length == 32768:
            assert all(layer.gradient_checkpointing for layer in layers)
            assert all(layer.experts._gemma_activation_budget == (0, 55 * GIB) for layer in layers)
        else:
            assert 0 < sum(layer.gradient_checkpointing for layer in layers) < 30
        raise RuntimeError("interrupted")
    if length == 32768:
        trainer.add_callback.assert_called_once()
        trainer.remove_callback.assert_called_once_with(trainer.add_callback.call_args.args[0])
    assert not sac.capacity_scope.fixed_tokens
    assert pool.capture_ceiling is None and not hasattr(pool, "counts")
    assert not model._forward_pre_hooks
    assert not any(hasattr(layer.experts, "_gemma_suffix_probe") for layer in layers)
    assert not hasattr(model, "_gemma_counts")
    assert not any(hasattr(layer.experts, "_gemma_counts") for layer in layers)
    rank_min.assert_called_once_with([72 * GIB, 1, length, -1, -length, length])
    assert [c.args for c in cap.call_args_list] == [(55 / 80, 0), (0.9, 0)]
    assert not any(hasattr(layer, "gradient_checkpointing") for layer in layers)


def test_uniform_defaults(monkeypatch):
    for key in ("SAC", "GRAPH", "EXPERT_FP8", "QUACK_NORM", "ATTENTION_MODE", "RETAIN_FP32_PROBS"):
        monkeypatch.delenv(f"HALO_OPT_GEMMA4_{key}", raising=False)
    monkeypatch.delenv("HALO_OPT_GEMMA_FLASH512_ENABLE", raising=False)
    settings = rank_uniform_settings()
    assert settings["HALO_OPT_GEMMA4_GRAPH"] and settings["HALO_OPT_GEMMA4_SAC"]
    assert not settings["HALO_OPT_GEMMA4_EXPERT_FP8"] and not settings["HALO_OPT_GEMMA4_QUACK_NORM"]
    assert settings["HALO_OPT_GEMMA4_ATTENTION_MODE"] == 2
    assert settings["HALO_OPT_GEMMA4_RETAIN_FP32_PROBS"] is True
    assert settings["HALO_OPT_GEMMA_FLASH512_ENABLE"] is False


@pytest.mark.parametrize("length", [8192, 16384])
def test_long_loss_tile_size(length):
    for n in (length // 2, length - 1, length):
        c = _gemma4_flce_chunk_mem_const(n, 2816, 262144, total_tokens=length)
        inc = -(-262144 // (2816 * c))
        rows = 1 << ((n - 1) // inc).bit_length()
        assert rows == 1024


def test_nonstandard_workloads_follow_byte_budgets():
    for batch, length in ((3, 509), (1, 1919), (2, 741)):
        shape = (batch, length, 2816)
        assert sac.DenseGraphPool.supports_shape(shape)
        assert _quack_gemma_shape(shape)
        assert sac.activation_plan(batch, length, 70 * GIB, fp8=True, static=True).retained == 30
    assert not sac.DenseGraphPool.supports_shape((9, 919, 2816))
    assert not _quack_gemma_shape((7, 919, 2816))
    assert not sac.activation_plan(7, 919, 70 * GIB, fp8=True, static=True).static_tokens
    assert sac.activation_plan(1, 16384, 70 * GIB).retained == 0


def test_fp8_is_opt_in(monkeypatch):
    for key in ("EXPERT_FP8", "DENSE_FP8", "LL_FP8", "FP8_WGRAD", "DENSE_FP8_GRAD"):
        monkeypatch.delenv(f"HALO_OPT_GEMMA4_{key}", raising=False)
    monkeypatch.delenv("HALO_GEMMA4_FP8", raising=False)
    settings = rank_uniform_settings()
    for key in ("EXPERT_FP8", "DENSE_FP8", "LL_FP8", "FP8_WGRAD", "DENSE_FP8_GRAD"):
        assert not settings[f"HALO_OPT_GEMMA4_{key}"]
    monkeypatch.setenv("HALO_GEMMA4_FP8", "1")
    settings = rank_uniform_settings()
    assert settings["HALO_OPT_GEMMA4_DENSE_FP8"] and settings["HALO_OPT_GEMMA4_EXPERT_FP8"]
    assert not settings["HALO_OPT_GEMMA4_LL_FP8"]
    monkeypatch.setenv("HALO_OPT_GEMMA4_EXPERT_FP8", "0")
    assert not rank_uniform_settings()["HALO_OPT_GEMMA4_EXPERT_FP8"]


def test_automatic_expert_budget_differs_from_explicit_limit(monkeypatch):
    key = "HALO_OPT_GEMMA4_RETAIN_MIB"
    monkeypatch.delenv(key, raising=False)
    assert rank_uniform_settings()[key] is None
    monkeypatch.setenv(key, "12288")
    assert rank_uniform_settings()[key] == 12288


def test_suffix_changes_only_the_boundary_between_complete_steps(monkeypatch):
    length = 8192
    limit = 70 * GIB
    plan = sac.activation_plan(1, length, limit)
    layers = torch.nn.Sequential(*[_Layer() for _ in range(30)])
    pool, counts = sac.DenseGraphPool(), Counter()
    opt = SimpleNamespace(state={})
    callback = sac._SuffixRetention(layers, plan, limit, (1, length), pool, counts)
    monkeypatch.setattr(sac, "memory_snapshot", lambda: Memory(80 * GIB, 22 * GIB, 55 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 40 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 52 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 55 * GIB)
    peer = limit
    monkeypatch.setattr(sac, "rank_min", lambda local: [min(local[0], peer)])

    def step(extra, *, size=length, capture=False, discard=False, head=True):
        callback.on_step_begin(None, None, None, optimizer=opt)
        callback.before_forward(layers, (), {"input_ids": torch.zeros(1, size)})
        assert callback.extra == extra
        for i, layer in enumerate(layers):
            assert layer.gradient_checkpointing == (i < 30 - plan.retained - extra)
        for layer in callback.layers:
            callback.observe(size * 9, False, discard)
        counts["supervised_head"] += int(head)
        pool.captures += int(capture)
        callback.on_step_end(None, None, None, optimizer=opt)

    with sac.decoder_retention(layers, plan, limit):
        funcs = [getattr(layer, "_gradient_checkpointing_func", None) for layer in layers]
        step(0)
        step(0)
        opt.state["weight"] = 1
        step(0, capture=True)
        step(0, head=False)
        step(0)
        peer = plan.suffix_bytes
        step(0)
        peer += 1
        step(1)
        step(1)
        peer = 0
        step(0)
        peer = limit
        step(2)
        step(0, size=length - 1)
        step(0)
        step(2, discard=True)
        step(0)
        step(0)
        assert [getattr(layer, "_gradient_checkpointing_func", None) for layer in layers] == funcs


@pytest.mark.parametrize("device,gib", [("H100", 80), ("H200", 141), ("B200", 180), ("B300", 288), ("SM120", 96)])
@pytest.mark.parametrize("fp8", [False, True])
def test_suffix_preserves_both_allocator_margins(monkeypatch, device, gib, fp8):
    total = gib * GIB
    limit = total * 9 // 10
    pool = sac.DenseGraphPool()
    layers = [SimpleNamespace() for _ in range(30)]
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: total // 3)
    monkeypatch.setattr(sac, "rank_min", lambda values: values)
    promoted = rolled_back = False
    for length in (4096, 8192, 16384, 24576, 32768, 49152, 65536):
        plan = sac.activation_plan(1, length, limit, fp8=fp8)
        if plan.uncached_layers or plan.retained == 30:
            assert not plan.suffix_bytes
            continue
        for pressure in (0, 5, 10, 20, 50, 90):
            allocated = limit * 3 // 5
            reserved = allocated + 2 * GIB
            memory = Memory(total, (total - reserved) * (100 - pressure) // 100, reserved, GIB, 0.9)
            monkeypatch.setattr(sac, "memory_snapshot", lambda m=memory: m)
            callback = sac._SuffixRetention(layers, plan, limit, (1, length), pool, Counter())
            callback.armed = callback.ready = callback.initialized = True
            callback.peak = allocated, reserved
            callback.observe(10 * length, False, False)
            callback.before_forward(SimpleNamespace(training=True), (torch.zeros(1, length),), {})
            if callback.extra:
                promoted = True
                cost = callback.extra * plan.suffix_bytes
                growth = (512 << 20) + (length + 7) * 65536 + 2 * length * 14080
                assert (
                    cost
                    + growth
                    + max(allocated + pool.byte_budget + GIB + memory.ceiling // 10, reserved + memory.ceiling // 32)
                    < memory.ceiling
                )
                assert callback.extra <= min(2, 30 - plan.retained)
            else:
                rolled_back = True
    assert promoted and rolled_back, device


@pytest.mark.parametrize("batch,length", [(4, 1024), (2, 2048), (1, 4096)])
@pytest.mark.parametrize("avail_gib", [70, 72])
def test_m1_reserves_branch_backward_before_skew_on_h100(batch, length, avail_gib):
    available = avail_gib * GIB
    ceiling = available - available // 32
    plan = sac.activation_plan(batch, length, available)
    assert plan.retained == 30
    spare = ceiling - plan.projected_bytes
    assert spare >= GIB
    bonus = min(spare, available // 64)
    assert bonus <= int(1.1 * GIB)
    assert plan.projected_bytes + bonus <= ceiling

    # Verify end-to-end pool wiring through gemma_activation_budget.
    cfg = SimpleNamespace(
        hidden_size=2816,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        top_k_experts=8,
        num_experts=128,
        moe_intermediate_size=704,
    )
    pool = sac.DenseGraphPool()
    layers = [
        SimpleNamespace(experts=SimpleNamespace(gate_up_proj=SimpleNamespace(requires_grad=True), dispatcher=None))
        for _ in range(30)
    ]
    layers[0].mlp = SimpleNamespace(_halo_graph_pool=pool)
    model = torch.nn.Module()
    model._halo_gemma4_flce_patched = True
    model.layers = layers
    model.config = SimpleNamespace(get_text_config=lambda: cfg)
    trainer = SimpleNamespace(
        add_callback=Mock(),
        remove_callback=Mock(),
        model=model,
        _ep_config=SimpleNamespace(
            ep_size=8, node_local=True, stage_world_size=8, expert_tp_size=1, use_grouped_gemm=True, fp32_experts=False
        ),
        _fsdp_wrapped=True,
        args=SimpleNamespace(gradient_accumulation_steps=1, max_length=length, per_device_train_batch_size=batch),
    )
    tokens = batch * length
    three_slot_charge = (
        3 * (tokens * 2816 + 3 * 2816 * 2112) * 2
        + 3 * (2 * tokens * 2816 + 3 * 2816 * 2112 + 2 * tokens * 2112) * 2
        + 3 * (3 * tokens * 2816 + 3 * 2816) * 2
    )
    with (
        patch.object(sac, "get_global_world_size", return_value=8),
        patch.object(sac, "rank_min", return_value=[available, batch, length, -batch, -length, tokens]),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.current_device", return_value=0),
        patch("torch.cuda.mem_get_info", return_value=(available, 80 * GIB)),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.memory_stats", return_value={}),
        patch("torch.cuda.memory.get_per_process_memory_fraction", return_value=0.9),
        patch("torch.cuda.memory.set_per_process_memory_fraction"),
        sac.gemma_activation_budget(trainer),
    ):
        assert pool.branch_backward is True
        assert pool.byte_budget == sac.GRAPH_BUDGET + bonus
        assert pool.byte_budget >= three_slot_charge + 512 * (1 << 20)
        assert plan.projected_bytes + (pool.byte_budget - sac.GRAPH_BUDGET) <= ceiling


def test_m1_preserves_h100_8k_safety_and_h200_headroom():
    # H100 80 GiB at 8192x1: partial retention stays strictly bounded and does not activate oversized graphs.
    h100_limit = int(72.98 * GIB)
    p8k_h100 = sac.activation_plan(1, 8192, h100_limit)
    assert 0 < p8k_h100.retained < 30
    assert p8k_h100.projected_bytes <= h100_limit - h100_limit // 32
    spare_8k = max(0, h100_limit - h100_limit // 32 - p8k_h100.projected_bytes)
    bonus_8k = min(spare_8k, h100_limit // 64)
    assert not sac.DenseGraphPool.supports_shape((1, 8192, 2816), bonus_8k)

    # H200 141 GiB: full retention + full 16x expert skew headroom + full branch-backward bonus at 4k and 8k.
    h200_limit = 127 * GIB
    for batch, length in ((4, 1024), (2, 2048), (1, 4096), (1, 8192)):
        plan = sac.activation_plan(batch, length, h200_limit)
        assert plan.retained == 30
        spare = h200_limit - h200_limit // 32 - plan.projected_bytes
        bonus = min(spare, h200_limit // 64)
        assert bonus == h200_limit // 64
        assert bonus >= 18 * batch * length * 2816


@pytest.mark.parametrize("retained", [0, 1, 3, 6])
def test_gemma4_mixed_retention_does_not_leak_shared_kv_states(retained):
    """Mixed reentrant checkpoint prefix + retained suffix must release Gemma4's KVSharingDict and all step
    activations/masks on every step without leaking across steps."""
    import gc
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel, KVSharingDict

    cfg = Gemma4TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        attention_k_eq_v=True,
        sliding_window=16,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        enable_moe_block=False,
        hidden_size_per_layer_input=0,
        num_kv_shared_layers=0,
    )
    model = Gemma4TextModel(cfg).to(torch.bfloat16)
    for layer in model.layers:
        layer.experts = SimpleNamespace()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def _live_storage_bytes_and_kv_dicts():
        gc.collect()
        seen = set()
        total = 0
        kv_dicts = 0
        for obj in gc.get_objects():
            obj_type = type(obj)
            if obj_type is KVSharingDict:
                kv_dicts += 1
            elif obj_type is torch.Tensor and obj.device.type == "cpu":
                storage = obj.untyped_storage()
                ptr = storage.data_ptr()
                if ptr not in seen:
                    seen.add(ptr)
                    total += storage.nbytes()
        return total, kv_dicts

    plan = sac.ActivationPlan(retained, 0, 1)
    history = []
    with sac.decoder_retention(model.layers, plan, 70 * GIB):
        for _ in range(4):
            ids = torch.randint(0, 128, (1, 32))
            out = model(input_ids=ids, use_cache=False)
            loss = out.last_hidden_state.sum()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            del ids, out, loss
            history.append(_live_storage_bytes_and_kv_dicts())
    assert all(kv == 0 for _, kv in history), f"leaked KVSharingDict instances: {history}"
    assert history[-1][0] == history[0][0], f"per-step tensor storage grew across steps: {history}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
