"""Time two training steps with independent memory prices and an all-rank replay decision."""

import json
from types import SimpleNamespace

import pytest
import torch

from halo.callbacks import gradient_checkpointing_plan as planner
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.kernels import gdn_cuda_graph, qwen35_router_graph
from halo.kernels.qwen35_replay_graph import DecoderReplayGraphs, segment_graphs
from halo.models import gradient_checkpointing_plan as policies
from halo.models import qwen35_trunk_graph as trunk
from halo.models.gradient_checkpointing_plan import StepMemory
from tests.common.gloo import run_gloo_ranks


def _compare_worker(rank):
    # The bottleneck switches ranks. A mean or a rank-zero decision gets this wrong.
    eager = (1250, 900)[rank]
    assert planner.agree_replay(eager, (950, 1224)[rank], True)
    assert not planner.agree_replay(eager, (950, 1225)[rank], True)
    assert not planner.agree_replay(eager, (950, 1300)[rank], True)
    assert not planner.agree_replay(eager, 700, rank == 0)
    assert not planner.agree_replay(eager, 700 * rank, True)

    fp = {"ep_tail_planning": True, "num_layers": 40}
    assert planner.retention_floor(fp, 0, 100, [1] * 40, rank == 0) == 40
    assert planner.retention_floor(fp, 0, 100, [1] * (40 - rank), True) == 40
    assert planner.retention_floor(fp, 0, 100, [1] * 40, True) == 0
    assert planner.retention_floor(fp, 6, 100, [1] * 40, True) == 6


def test_worst_rank_strict_margin_and_veto():
    run_gloo_ranks(_compare_worker, 2)


@pytest.mark.parametrize("depth", [1, 5, 17, 40])
def test_retention_fills_stride_gaps_and_recovers_from_unfinished_plans(depth):
    fp = {"ep_tail_planning": True}
    choices = policies.ep_policies(depth)
    assert len(choices) == depth + 1
    assert all((k, 0) in choices for k in policies.candidate_policies(depth))
    step = StepMemory(10, 10, 10, 4, 1, 10, 0)
    peaks = policies.ep_policy_peaks(step, [4] * depth, [10] * depth, choices)
    for i, (stride, tail) in enumerate(choices):
        plan = policies.GradientCheckpointingPlan(stride, fp, unchecked_tail=tail)
        assert policies.recompute_floor_index(plan, fp, depth) == min(i + 1, depth)
        assert peaks[i] == 10 + 3 * (depth - i)
        index, _, _, _ = planner.resolve_ep_allocation(choices, peaks, peaks[i], 0, [], prefer_gates=False)
        assert index == i


@pytest.mark.parametrize("trial", [None, "capture"])
def test_layer_probe_separates_shared_pool_and_direct_expert_storage(monkeypatch, trial):
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer._gradient_checkpointing_func = lambda func, x: func(x)
    cache = DecoderReplayGraphs(segments=True)
    cache.trial = trial
    monkeypatch.setattr(planner, "segment_graphs", cache)
    monkeypatch.setattr(planner, "plan_layers", lambda model: [layer])
    allocations = iter([50, 70, 214])
    reader = planner.MemoryReader(lambda: next(allocations), lambda: 220, lambda: 240, lambda: None, lambda: 0)
    probe = planner.StepMemoryProbe(layer, reader, price_layers=True, measure_saved=True)
    x = torch.ones(4, requires_grad=True)

    def capture(x):
        assert hasattr(layer.mlp, "_halo_split_extra_bytes")
        cache.stats["capture_allocated"] = 128
        cache.pool_bytes["cpu"] = 160
        layer.mlp._halo_split_extra_bytes = 24
        return x.sigmoid()

    try:
        monkeypatch.setattr(planner, "in_backward_pass", lambda: False)
        layer._gradient_checkpointing_func(torch.sigmoid, x)
        monkeypatch.setattr(planner, "in_backward_pass", lambda: True)
        layer._gradient_checkpointing_func(capture, x)
    finally:
        reading = probe.close()
    assert reading.layer_recompute_bytes == (16 if trial else 144)
    assert probe.pool_at_end == [160 if trial else 0]
    assert probe.saved_bytes == [16 + 24]
    assert probe.costs == [16 + 24 + x.nbytes if trial else 144]
    assert not hasattr(layer.mlp, "_halo_split_extra_bytes")


class _Probe:
    def __init__(self, model, reader, *, price_layers, measure_saved):
        assert price_layers and measure_saved
        assert all(layer.gradient_checkpointing for layer in model)
        self.measure_saved = self.complete = True
        self.resident = 20
        self.saved_bytes = [10] * len(model)
        self.costs = [11] * len(model)
        self.replay_end = [60] * len(model)
        self.pool_at_end = [0] * len(model)
        self.gate_prices = [3] * len(model)

    def close(self):
        peak = 60 + sum(segment_graphs.pool_bytes.values())
        self.replay_end[0] = peak
        self.pool_at_end[0] = peak - 60
        head = 50
        if segment_graphs.trial == "capture":
            if self.problem == "missing":
                self.replay_end[-1] = 0
            if self.problem == "head":
                head = peak
            if self.problem == "workspace":
                # A late allocation peaks above all observed ends, but the
                # largest end after charging pools belongs to another layer.
                self.replay_end[1] = 70
                peak += 1
        return StepMemory(peak, head, peak, 11, 1, peak, 0)


@pytest.fixture
def comparison(monkeypatch, tmp_path):
    model = [SimpleNamespace(gradient_checkpointing=True, mlp=SimpleNamespace(_split_admitted=True)) for _ in range(4)]
    fp = {
        "ep_compare_replay": True,
        "ep_segments": True,
        "ep_layer_states": True,
        "ep_split": True,
        "ep_tail_planning": True,
        "ep_retention_guard": True,
        "ep_activation_fraction": 1.0,
        "num_layers": len(model),
        "per_device_train_batch_size": 5,
        "max_length": 773,
    }
    context = SimpleNamespace(fixed_length_rows=True, num_layers=len(model), fingerprint=fp)
    events = []
    monkeypatch.setattr(planner, "StepMemoryProbe", _Probe)
    monkeypatch.setattr(policies, "plan_layers", lambda model: model)
    monkeypatch.setattr(planner, "plan_layers", lambda model: model)
    monkeypatch.setattr(planner, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("reclaim"))
    monkeypatch.setenv("HALO_OPT_HF_LAYER_STATES", "1")
    monkeypatch.setenv("HALO_OPT_HF_TWO_CHUNK_EP", "1")
    args = SimpleNamespace(output_dir=str(tmp_path))
    reader = SimpleNamespace(free=lambda: 0, ceiling=lambda: 100)
    segment_graphs.clear()

    def run(replay_ns=900, *, pool=30, mismatch=0, hits=True, remaining=7, floor=0, problem=None):
        monkeypatch.setattr(_Probe, "problem", problem, raising=False)
        reader.peak = lambda: 101 if problem == "timed_peak" else 90
        # Count from the start of this process, including on resume.
        state = SimpleNamespace(global_step=40, max_steps=40 + remaining)
        times = iter([100, 1100, 2000, 2000 + replay_ns])
        monkeypatch.setattr(planner, "time", SimpleNamespace(perf_counter_ns=lambda: next(times)))
        callback = planner.GradientCheckpointingPlanCallback(
            context, total_device_bytes=120, reader=reader, floor_index=floor
        )
        schedule = []
        for step in range(1, remaining + 1):
            callback.on_step_begin(args, state, None, model=model)
            mode = segment_graphs.trial
            assert all(layer.mlp._split_admitted for layer in model)
            assert not gdn_cuda_graph.gdn_cuda_graph_enabled()
            schedule.append((mode, sum(layer.gradient_checkpointing for layer in model)))
            segment_graphs.input_shape = (3 if step == mismatch else 5, 773)
            if mode == "capture":
                assert not segment_graphs.sealed and segment_graphs.capture_limit == 40
                segment_graphs.pool_bytes["cpu"] = pool
                segment_graphs.stats["retained_backward"] += 2
            if mode == "replay":
                assert segment_graphs.sealed
                if hits:
                    segment_graphs.stats["backward"] += 1
            state.global_step += 1
            callback.on_step_end(args, state, None, model=model)
        callback.on_train_end(args, state, None, model=model)
        record = json.loads((tmp_path / RUN_PLAN_FILE).read_text())
        assert record["finished"] and record["every_n_layers"] == callback.plan.every_n_layers
        assert all(layer.mlp._halo_unchecked_expert != layer.gradient_checkpointing for layer in model)
        return schedule

    yield run, events
    segment_graphs.clear()


@pytest.mark.parametrize("duration,keep", [(979, True), (980, False), (1100, False)])
def test_fully_retained_eager_competes_with_budgeted_replay(comparison, duration, keep):
    run, events = comparison
    winner = ("replay", 3) if keep else ("eager", 0)
    assert run(duration) == [
        ("eager", 4),
        ("eager", 4),
        ("eager", 0),
        ("capture", 4),
        ("replay", 3),
        winner,
        winner,
    ]
    assert bool(segment_graphs.pool_bytes) == keep
    assert events == ["sync", "barrier", "sync", "reclaim", "sync", "barrier", "sync"]


@pytest.mark.parametrize(
    "kwargs", [
        {"pool": 0}, {"pool": 41}, {"hits": False},
        *({"mismatch": n} for n in range(2, 6)),
        *({"problem": name} for name in ("missing", "head", "workspace", "timed_peak")),
    ]
)
def test_incomplete_or_incomparable_sample_releases_graphs(comparison, kwargs):
    run, _ = comparison
    assert run(**kwargs)[-1] == ("eager", 4 if kwargs.get("mismatch") == 2 else 0)
    assert not segment_graphs.pool_bytes and segment_graphs.sealed


def test_short_run_and_restart_floor(comparison):
    run, events = comparison
    assert run(remaining=4, floor=1)[-1] == ("eager", 1)
    assert not events


def test_comparison_disables_independent_graph_pools(monkeypatch):
    cache = DecoderReplayGraphs(segments=True)
    cache.trial = "eager"
    monkeypatch.setattr(trunk, "segment_graphs", cache)
    monkeypatch.setattr(qwen35_router_graph, "segment_graphs", cache)
    with torch.no_grad():
        assert not trunk._original(None)
        assert qwen35_router_graph.RouterGraphPool().run(None, None, None, 8) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
