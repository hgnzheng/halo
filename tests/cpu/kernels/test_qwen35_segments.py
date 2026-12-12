"""Exercise the decoder boundaries and rank decisions without a CUDA device."""

from contextlib import ExitStack
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from halo.callbacks import efficiency
from halo.callbacks import gradient_checkpointing_plan as plan
from halo.entrypoints import qwen35_execution as execution
from halo.kernels import qwen35_replay_graph as replay
from halo.model_loading.liger.qwen3_5_flce import _divide_masked_loss
from halo.models import qwen35_trunk_graph as trunk
from halo.optimizers import adamw_bf16 as adam
from halo.trainers import distributed_trainer as trainer
from tests.cpu.kernels.test_qwen35_execution import config  # noqa: F401


@pytest.mark.parametrize("length,batch,allowed", [(1024, 1, True), (2048, 1, True), (4096, 1, True),
                                                  (1024, 7, True), (2048, 3, True), (6144, 1, True),
                                                  (769, 1, True), (8192, 1, True)])
def test_shape_limits_and_retention(length, batch, allowed, monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_SEGMENTS", "1")
    assert execution.resolve_qwen35_execution(length, batch)["HALO_OPT_HF_SEGMENTS"] == allowed
    fp = {"max_length": length, "per_device_train_batch_size": batch}
    saved = [12345] * 40
    required = sum(saved)  # The reader has already deducted the reserve.
    monkeypatch.setattr(plan, "rank_min", lambda xs: xs)
    assert plan.retention_floor(fp, 0, required, saved, True) == 0
    assert plan.retention_floor(fp, 0, required - 1, saved, True) == 1
    assert plan.retention_floor(fp, 0, required, saved, False) == 1
    assert plan.retention_floor(fp, 3, required, saved, True) == 3
    monkeypatch.setattr(plan, "rank_min", lambda xs: [-1])
    assert plan.retention_floor(fp, 0, required + 1000, saved, True) == 1


@pytest.mark.parametrize("local,other", [(False, True), (True, False), (True, True)])
def test_native_check_is_collective(config, monkeypatch, local, other):  # noqa: F811
    monkeypatch.setattr(execution, "rank_min", lambda xs: [min(xs[0], int(other))])
    monkeypatch.setattr(execution, "matches_native_conv", lambda device: local)
    with ExitStack() as stack:
        execution.configure_qwen35_execution(stack, *config, full_text=True)
        assert execution.env_flag("HALO_OPT_HF_CONV_QKV") == (local and other)


def test_aliased_activation_storage_excludes_inputs_and_parameters():
    x = torch.ones(16, requires_grad=True)
    layer = torch.nn.Linear(16, 16)
    meter = plan._ActivationBytes(layer, (x,))
    tmp = x.square()
    for tensor in (layer.weight.T, layer.bias, x[:1], tmp[4:8], tmp):
        assert not meter.pack(tensor).requires_grad
    assert meter.complete and sum(meter.saved.values()) == 64


def test_segment_families_share_two_shapes_only():
    entries = []
    for length in (1024, 2048):
        shape = torch.Size((1, length, 2048))
        for family in ("linear_attention", "full_attention", "post"):
            assert replay._segment_fits(entries, shape[:2], family)
            entries.append((((family, 1), ((shape, torch.bfloat16, True),)), None))
            assert not replay._segment_fits(entries, shape[:2], family)
    assert not replay._segment_fits(entries, (1, 4096), "post")


def test_packed_sequences_never_become_dense_by_shape():
    x = torch.ones(1, 16, 2)
    t = torch.tensor([0, 16])
    markers = {"cu_seq_lens_q": t, "cu_seq_lens_k": t, "max_length_q": 16, "max_length_k": 16}
    assert trunk._dense_arguments(x, None, markers)
    assert not trunk._dense_arguments(x.expand(3, -1, -1), None, markers)
    assert not trunk._dense_arguments(x, t, {})
    assert not trunk._dense_arguments(x, None, {**markers, "cu_seq_lens_q": torch.tensor([0, 8, 16])})
    assert not trunk._dense_arguments(x, None, {"seq_idx": t})


@pytest.mark.parametrize("length,batch", [(768, 1), (1536, 1), (3072, 1), (5120, 1), (6144, 1), (1024, 7), (2048, 3)])
def test_dense_replay_budget_and_dispatch(length, batch):
    budget = 2 * replay.segment_bytes(batch, length)
    assert replay.segment_shape(batch, length, budget)
    assert not replay.segment_shape(batch, length, budget - 1)
    assert not replay.segment_shape(0, length)
    flags = execution.resolve_qwen35_execution(length, batch)
    assert all(flags["HALO_OPT_HF_" + key] for key in ("SEGMENTS", "LAYER_STATES", "WIDE_GRAPH", "CONV_QKV"))
    assert flags["HALO_OPT_HF_TWO_CHUNK_EP"] == (batch > 1)
    assert not any(value for key, value in flags.items() if "FP8" in key)


@pytest.mark.parametrize("seed", [7, 42, 113, 425, 2026])
def test_replay_router_promotes_both_operands_before_projection(seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(257, 128, dtype=torch.bfloat16, generator=rng)
    w = torch.randn(64, 128, dtype=torch.bfloat16, generator=rng) / 16
    bias = torch.randn(64, generator=rng) * 1e-4
    scores = torch.nn.functional.linear(x.float(), w.float())
    ids = (scores.softmax(-1) + bias).topk(8).indices
    weights = scores.gather(-1, ids).softmax(-1)
    actual = trunk._select(x, w, bias, 8)
    assert torch.equal(ids, actual[0]) and torch.equal(weights, actual[1])
    rounded = torch.nn.functional.linear(x, w).float()
    assert not torch.equal(weights, rounded.gather(-1, ids).softmax(-1))


def test_indices_are_outputs_but_have_no_cotangent():
    x = torch.randn(4, 9, requires_grad=True)
    weight = torch.randn(8, 9, requires_grad=True)
    ids, coefficients = trunk._select(x, weight, torch.zeros(8), 2)
    grads = torch.randn_like(coefficients)
    expected = torch.autograd.grad(coefficients, (x, weight), grads, retain_graph=True)
    got = replay._derivatives((ids, coefficients), (x, weight), (None, grads))
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    pair = SimpleNamespace(dys=(None, torch.empty_like(grads)))
    replay._stage_gradients(pair, (None, grads))
    assert torch.equal(pair.dys[1], grads)


@pytest.mark.parametrize("kind", ["linear_attention", "full_attention"])
def test_pre_route_and_post_residual_preserve_gradients(monkeypatch, kind):
    class Experts(torch.nn.Module):
        _shared_expert_attr = "shared"

        def __init__(self):
            super().__init__()
            self.gate = torch.nn.Linear(5, 4, bias=False)
            self.shared = torch.nn.Linear(5, 5, bias=False)

        def segment_router_inputs(self, hidden):
            return self.gate.weight, torch.zeros(4), 2

        def forward(self, hidden, decoder_route):
            ids, weights = decoder_route
            return hidden * (ids * weights).sum(-1).view(1, -1, 1)

        def _shared_expert_output(self, hidden):
            return self.shared(hidden)

    x = torch.randn(1, 7, 5, requires_grad=True)
    mlp = Experts()
    layer = SimpleNamespace(mlp=mlp, block_type=kind, post_attention_layernorm=SimpleNamespace(weight=None))
    monkeypatch.setattr(trunk, "can_join_qwen35_residual", lambda *args: False)
    monkeypatch.setattr(trunk, "_unhooked", lambda m: True)
    spec = ("projection", lambda t: (t + t, t.square()), (x,))
    monkeypatch.setattr(trunk, "_rectangular_replay", lambda *args, **kwargs: spec)
    monkeypatch.setattr(trunk, "_attention_segment", lambda *args: spec)
    monkeypatch.setattr(replay.segment_graphs, "run", lambda policy, body, args, **kw: body(*args))
    got = trunk._decoder_segments(None, layer, x, None, None, None)
    states = x.square()
    logits = mlp.gate(states.flatten(0, 1))
    ids = logits.softmax(-1).topk(2).indices
    weights = logits.gather(-1, ids).softmax(-1)
    want = x + x + (mlp(states, (ids, weights)) + mlp.shared(states))
    assert torch.equal(got, want)
    args = (x, *mlp.parameters())
    torch.testing.assert_close(torch.autograd.grad(got.sum(), args), torch.autograd.grad(want.sum(), args))


def test_device_window_selects_live_lr_and_rollback_seeds(monkeypatch):
    p = torch.nn.Parameter(torch.ones(2))
    groups = [{"lr": 0.02, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.1},
              {"lr": 0.03, "betas": (0.8, 0.95), "eps": 1e-6, "weight_decay": 0.0}]
    state = {p: {"step": 11}}
    window = adam.AdamStepWindow([p], 11, "cpu", 0, 3)
    seen = []
    for step in range(1, 26):
        with monkeypatch.context() as m:
            def fail(*args, **kwargs):
                raise AssertionError("unexpected host read")
            for name in ("item", "tolist", "cpu", "__float__", "__int__", "__bool__"):
                m.setattr(torch.Tensor, name, fail)
            bad = step in (3, 4, 17)
            skip = window.stage(step, torch.tensor(float("inf") if bad else 2.0))
            state[p]["step"] += 1
            groups[0]["lr"] *= 0.98
            window.prepare(groups)
            tables = torch.empty(7, 2, dtype=torch.int64), torch.empty(8, 2)
            window.select((0, 1), (15, 83), *tables)
            window.index.add_(~skip)
        applied = 12 + len(seen)
        assert torch.equal(tables[0][2], torch.tensor([adam.sr_seed_pair(adam._SR_KEY, applied, i)[0] for i in (15, 83)]))
        assert torch.equal(tables[1][2:4], torch.tensor([adam._step_hparams(g, applied)[2:4] for g in groups]).T)
        if not bad:
            seen.append(step)
    assert len(window.finish(state)) == 25
    assert state[p]["step"] == 33


def test_fatal_streak_keeps_updates_masked_and_discards_fresh_state():
    p = torch.nn.Parameter(torch.ones(2))
    state = {p: {"step": 3}}
    window = adam.AdamStepWindow([p], 0, "cpu", 1, 2, [p])
    for step, value in enumerate((float("nan"), float("inf"), 1.0)):
        assert window.stage(step, torch.tensor(value))
    window.finish(state)
    assert not state


def test_efficiency_preserves_all_step_boundaries_and_denominators(monkeypatch):
    source = torch.nn.Module()
    callback = efficiency.EfficiencyCallback(SimpleNamespace(cp_size=1, data_parallel_size=2), n_warmup_steps=5)
    callback._attention_source = ref(source)
    callback.training_args = SimpleNamespace(per_device_train_batch_size=1, gradient_accumulation_steps=1)
    callback._max_seq_len = 25
    monkeypatch.setattr(efficiency, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(callback, "_record_memory", lambda: None)
    monkeypatch.setattr(efficiency, "mark_boundary", iter(float(i) for i in range(1, 26)).__next__)
    state = SimpleNamespace(num_input_tokens_seen=0, max_steps=25)
    control = SimpleNamespace(should_log=False, should_save=False, should_evaluate=False, should_training_stop=False)
    callback._run.step_start = 0.0
    for i in range(1, 26):
        state.global_step = i
        source._device_step_work = torch.tensor([2 * i, 0.5], dtype=torch.float64)
        callback.on_step_end(None, state, control)
        if i < 25:
            assert len(callback._device_steps) == i
    assert callback.measured_step_times == (1.0,) * 20
    assert state.num_input_tokens_seen == 650
    assert callback._run.elapsed_cluster_tokens == 620 and callback._run.elapsed_data_wait == 5


@pytest.mark.parametrize("count", [0, 5, torch.tensor(0), torch.tensor(5)])
def test_masked_loss_denominator(count):
    x = torch.ones(2, requires_grad=True)
    loss = _divide_masked_loss(x.sum() * 0, count)
    loss.backward()
    assert torch.isnan(loss) if count == 0 else loss == 0
    assert torch.equal(x.grad, torch.zeros_like(x))


def test_fused_window_uses_applied_steps_on_cold_and_cached_launches(monkeypatch):
    class Parameter(torch.nn.Parameter):
        @property
        def is_cuda(self):
            return True

    class Kernel:
        def __getitem__(self, key):
            return lambda *args, **kw: observed.append((args[4], args[5], args[8]))

    p = Parameter(torch.zeros(32, dtype=torch.bfloat16))
    p.grad = torch.ones_like(p)
    observed = []
    launches = []
    monkeypatch.setattr(adam, "_tensors_per_launch", lambda device: 16)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(adam, "_adam_bf16_sr_kernel", Kernel())

    def enqueue(updates, index, hp, programs, scale, skip, size):
        launches.append(adam._build_chunk_plan(False, updates, [0], [adam.sr_param_index("w")]))
        observed.append((index, hp, skip))

    def staging(pool, slot, n):
        return torch.empty((32 + 8 * adam._INDEX_ROWS) * n, dtype=torch.uint8), None

    monkeypatch.setattr(adam, "_launch_fused", enqueue)
    monkeypatch.setattr(adam, "_acquire_tables", staging)
    monkeypatch.setattr(adam, "_upload_tables", lambda buf, done, device, n: adam._table_views(buf, n))
    opt = adam.AdamWBF16([("w", p)], lr=0.01)
    window = opt.begin_step_window(torch.tensor(0.0), 0, 2)
    for i, value in enumerate((float("inf"), 1.0, 1.0)):
        opt.skip_next_step_if(window.stage(i + 1, torch.tensor(value)))
        opt.step()
        if not i:
            opt._static_plan = adam._AdamStaticPlan(
                group_param_ids=((id(p),),), expert_ids_ref=None, has_expert_div=False,
                chunks=tuple(launches), fused_params=(p,), no_grad_params=(), all_params=(p,),
            )
    assert len(launches) == 1
    assert len(observed) == 3
    for i, (idx, hp, skip) in enumerate(observed):
        step = max(i, 1)
        assert skip == (i == 0)
        assert idx[2, 0] == adam.sr_seed_pair(adam._SR_KEY, step, adam.sr_param_index("w"))[0]
        assert torch.equal(hp[:6, 0], torch.tensor(adam._step_hparams(opt.param_groups[0], step)))
    window.finish(opt.state)
    assert opt.state[p]["step"] == 2


def test_trainer_stages_device_work_once(monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_DEFER_METRICS", "1")
    monkeypatch.setattr(trainer, "collective_device", lambda: torch.device("cuda"))
    monkeypatch.setattr(trainer, "world_sum_tensor", lambda values: torch.tensor(values) * 2)
    mixin = trainer.DistributedTrainerMixin
    instance = SimpleNamespace(
        args=SimpleNamespace(include_num_input_tokens_seen="all"), _device_step_work=None, _pending_step_work=None,
        _unsummed_input_tokens=1024, _data_wait_seconds=0.25, _local_attention_work_accum=torch.tensor([64.0, 1.0]),
    )
    mixin.stage_step_work(instance)
    mixin.stage_step_work(instance)
    assert torch.equal(instance._device_step_work, torch.tensor([2048.0, 0.5, 64.0, 1.0]))
    assert instance._unsummed_input_tokens == 0 and instance._data_wait_seconds == 0.0
    assert instance._local_attention_work_accum is None


def test_post_combine_captures_shared_expert_gate_and_residual(monkeypatch):
    class Shared(torch.nn.Module):
        _halo_liger_patched_role = "glu_mlp"
        _halo_glu_mul = trunk.GluCombine.silu()

        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(5, 7, bias=False)
            self.up_proj = torch.nn.Linear(5, 7, bias=False)
            self.down_proj = torch.nn.Linear(7, 5, bias=False)

    shared = Shared()
    gate = torch.nn.Linear(5, 1, bias=False)
    mlp = SimpleNamespace(shared=shared, shared_expert_gate=gate, _shared_expert_attr="shared")
    states, routed, residual = (torch.randn(1, 4, 5, requires_grad=True) for _ in range(3))
    calls = []

    def run(policy, body, args, **kwargs):
        calls.append((policy, kwargs))
        return body(*args)

    monkeypatch.setattr(replay.segment_graphs, "run", run)
    actual = trunk._post_combine(mlp, states, routed, residual, existing_only=True, forward_only=False)
    gated = shared._halo_glu_mul(shared.gate_proj(states), shared.up_proj(states))
    expected = residual + (routed + shared.down_proj(gated) * gate(states).sigmoid())
    assert torch.equal(actual, expected)
    leaves = (states, routed, residual, *shared.parameters(), gate.weight)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), leaves), torch.autograd.grad(expected.sum(), leaves))
    assert calls == [(("post", shared._halo_glu_mul, trunk.fused_glu_enabled()), {"existing_only": True, "forward_only": False})]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
