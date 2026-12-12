"""Memory accounting and the all-rank vote for selective Muse attention retention."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.callbacks import muse_memory
from halo.distributed.tensor_parallel.muse_glimmer import checkpoint_budget as budget
from halo.hardware import DeviceCapabilities

GIB = 1 << 30


@pytest.fixture
def model(monkeypatch):
    cfg = SimpleNamespace(
        hidden_size=6656,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        intermediate_size=19968,
        vocab_size=202048,
    )
    layers = [torch.nn.Identity() for _ in range(52)]
    for i, layer in enumerate(layers):
        layer.gradient_checkpointing = True
        layer._muse_capture = False
        layer._muse_keep_attention = False
        layer.self_attn = SimpleNamespace(sliding_window=None if i % 4 == 3 else 2048)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (16 * GIB, 80 * GIB))
    monkeypatch.setattr(
        DeviceCapabilities, "probe", lambda d: DeviceCapabilities(9, 0, 132, *reversed(torch.cuda.mem_get_info(d)))
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 55 * GIB)
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda d: 1.0)
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda d: {
            "allocated_bytes.all.peak": 55 * GIB,
            "reserved_bytes.all.current": 63 * GIB,
            "inactive_split_bytes.all.current": GIB,
        },
    )
    return SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        config=SimpleNamespace(text_config=cfg),
        parameters=lambda: iter([torch.tensor(0)]),
        _muse_graph_length=0,
        _muse_selective=True,
    )


@pytest.mark.parametrize("batch,length", [(7, 1024), (3, 2048), (1, 8192), (1, 16384), (1, 32768), (2, 32768)])
def test_shape_limit(model, monkeypatch, batch, length):
    def vote(value, op):
        assert op == dist.ReduceOp.MIN

    monkeypatch.setattr(dist, "all_reduce", vote)
    args = SimpleNamespace(max_length=length, per_device_train_batch_size=batch)
    cfg = model.config.text_config
    obs = batch, length, 2
    replay = batch * length * 141204
    retained, price = budget.adapt(model, args, SimpleNamespace(layer_recompute_bytes=replay), obs)
    cost, extra = budget.attention_budget(cfg, batch, length, obs, 52, replay)
    assert price == cost
    limit = budget.peak_limit("cuda")
    assert limit == 70 * GIB
    assert len(retained) == min(52, max(0, (limit - 55 * GIB - extra) // cost))
    assert all(layer.gradient_checkpointing for layer in model.model.language_model.layers)
    assert all(layer._muse_keep_attention for layer in retained)
    if length in (8192, 16384):
        assert retained
    if length == 32768 and batch == 2:
        # A low synthetic baseline permits one layer. With only 5 GiB left,
        # the projected workspace alone should veto any retention.
        assert len(retained) == 1
        assert not budget.ReplayBudget(limit - 65 * GIB, extra, price, 1).count(52)
    # A shorter probe must cover growth in both the checkpoint inputs and the replay.
    _, shorter = budget.attention_budget(cfg, batch, length, (batch, length // 2, 2), 52, replay // 2)
    assert shorter >= extra + replay // 2


@pytest.mark.parametrize(
    "reason", ["no replay", "no shape", "capacity", "fragmentation", "fraction", "peer", "partial"]
)
def test_veto(model, monkeypatch, reason):
    monkeypatch.setattr(dist, "all_reduce", lambda v, op: None)
    if reason == "peer":
        monkeypatch.setattr(budget, "compute_rank_min_budget", lambda *a, **kw: 0)
    if reason == "fragmentation":
        monkeypatch.setattr(
            torch.cuda,
            "memory_stats",
            lambda d: {"reserved_bytes.all.current": 63 * GIB, "inactive_split_bytes.all.current": 24 * GIB},
        )
    if reason == "capacity":
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (0, 96 * GIB))
    if reason == "fraction":
        monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda d: 0.7)
    if reason == "partial":
        model.model.language_model.layers[1].gradient_checkpointing = False
    args = SimpleNamespace(max_length=8192, per_device_train_batch_size=1)
    reading = None if reason == "no replay" else SimpleNamespace(layer_recompute_bytes=GIB)
    observed = None if reason == "no shape" else (1, 8192, 2)
    assert not budget.adapt(model, args, reading, observed)[0]
    assert not any(layer._muse_keep_attention for layer in model.model.language_model.layers)


@pytest.mark.parametrize(
    "length,allowed", [(768, True), (1536, True), (3072, True), (5120, True), (6144, True), (12288, False)]
)
@pytest.mark.parametrize("probe", ["full", "shorter", "low_memory"])
def test_replay_memory_vote(model, monkeypatch, length, allowed, probe):
    model._muse_selective = False
    model._muse_decoder = True
    model._muse_graph_length = length
    cfg = model.config.text_config
    cfg._attn_implementation = "flash_attention_2"
    layers = model.model.language_model.layers
    for i, layer in enumerate(layers):
        layer._muse_segment = i // 2
    seen = length - int(probe == "shorter")
    if probe == "low_memory":
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (0, 80 * GIB))

    def vote(values, op):
        assert op == dist.ReduceOp.MIN
        assert values[0] == -values[1] == len(layers)

    monkeypatch.setattr(dist, "all_reduce", vote)
    args = SimpleNamespace(max_length=length, per_device_train_batch_size=1)
    reading = SimpleNamespace(layer_recompute_bytes=seen * 141204)
    budget.adapt(model, args, reading, (1, seen, 2))
    assert all(not layer._muse_capture for layer in layers)
    assert bool(model._muse_trial) == (allowed and probe == "full")
    if model._muse_trial:
        assert model._muse_trial.count(len(layers)) % 2 == 0


@pytest.mark.parametrize(
    "major,minor,size,p2p",
    [(9, 0, 80, True), (9, 0, 141, True), (10, 0, 180, True), (10, 3, 288, True), (12, 0, 96, False)],
)
def test_multirow_limits(model, monkeypatch, major, minor, size, p2p):
    monkeypatch.setattr(
        DeviceCapabilities,
        "probe",
        lambda d: DeviceCapabilities(major, minor, 128, size * GIB, (size - 64) * GIB, p2p),
    )
    monkeypatch.setattr(dist, "all_reduce", lambda v, op: None)
    args = SimpleNamespace(max_length=4096, per_device_train_batch_size=6)
    model._muse_graph_length = 4096 if p2p else 0
    model._muse_decoder = True
    model.config.text_config._attn_implementation = "flash_attention_2"
    retained, price = budget.adapt(model, args, SimpleNamespace(layer_recompute_bytes=24576 * 141204), (6, 4096, 2))
    assert retained and all(layer._muse_keep_attention for layer in retained)
    assert len(retained) * price <= budget.peak_limit("cuda") - 55 * GIB
    assert bool(model._muse_trial) == (size > 96 and p2p)


def test_warmup_and_rollback(monkeypatch, model):
    args = SimpleNamespace(max_length=16384, per_device_train_batch_size=1)
    layers = model.model.language_model.layers
    probe = SimpleNamespace(close=lambda: SimpleNamespace(layer_recompute_bytes=2 * GIB))
    monkeypatch.setattr(muse_memory, "StepMemoryProbe", lambda m, reader: probe)

    def agree(n, op):
        if op == dist.ReduceOp.MIN:
            assert n[0] == len(layers)
            n[2] = -6 * GIB
        else:
            assert op == dist.ReduceOp.MAX and n.item() == 1

    monkeypatch.setattr(dist, "all_reduce", agree)
    cb = muse_memory.MuseMemoryCallback()
    cb.on_step_begin(args, None, None, model)
    cb.on_step_begin(args, None, None, model)
    assert cb.probe is probe
    layers[0](torch.empty(1, 16384, 1, dtype=torch.bfloat16))
    cb.on_step_end(args, None, None, model)
    assert cb.retained == [layers[47], layers[51]]
    assert not layers[0]._forward_pre_hooks
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 70 * GIB + 1)
    cb.on_step_begin(args, None, None, model)
    cb.on_step_end(args, None, None, model)
    assert cb.active == [layers[51]] and not layers[47]._muse_keep_attention
    cb.on_train_end(args, None, None, model)
    assert all(layer.gradient_checkpointing and not layer._muse_keep_attention for layer in layers)


def test_replay_restores_resident_suffix(model, monkeypatch):
    layers = model.model.language_model.layers
    model._muse_fsdp_units = tuple((i, i + 1) for i in range(0, len(layers), 2))
    policies = {}
    for i, layer in enumerate(layers):

        def set_policy(flag, *, recurse, index=i):
            assert not recurse
            policies[index] = flag

        layer.set_reshard_after_forward = set_policy
    model._muse_selective = False
    model._muse_decoder = True
    model.config.text_config._attn_implementation = "flash_attention_2"
    model._muse_graph_length = 1024
    model.model.language_model._muse_replay = SimpleNamespace(
        graphs={}, stream=None, calls=0, storage_bytes=lambda n: n
    )
    monkeypatch.setattr(dist, "all_reduce", lambda v, op: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(budget, "shape_budget", lambda *a, **kw: (GIB, 4 * GIB if kw.get("graph") else 0))
    prices = budget.Prices(((2 * GIB, 30),) * 26, (10,) * 52)
    graph_prices = budget.Prices(((2 * GIB, 30),) * 4 + ((2 * GIB, 0),) * 22, (10,) * 52)
    args = SimpleNamespace(max_length=1024, per_device_train_batch_size=1)
    layers_kept, _ = budget.adapt(
        model, args, SimpleNamespace(layer_recompute_bytes=1), (1, 1024, 2), (prices, graph_prices)
    )
    assert len(layers_kept) == 1 and {i for i, flag in policies.items() if not flag} == set(range(38, 52, 2))
    cb = muse_memory.MuseMemoryCallback()
    cb.active, cb.trial, cb.steps = layers_kept, [1], 3
    cb.on_step_begin(args, None, None, model)
    assert {i for i, flag in policies.items() if not flag} == set(range(44, 52, 2))
    cb.on_step_end(args, None, None, model)
    assert cb.trial is None and cb.active == layers_kept
    assert {i for i, flag in policies.items() if not flag} == set(range(38, 52, 2))
    cb.on_train_end(args, None, None, model)
    assert not any(policies.values())


def test_mixed_plan_matches_exhaustive_search():
    prices = budget.Prices(((7, 12), (6, 4)), (7, 4, 3, 2), (6, 5, 1, 4))
    for available in range(50):
        choice = prices.allocate(available, 4, 1, full_price=8)
        assert choice.weight_bytes + 4 * (choice.layers + choice.upgraded) <= available
        assert 0 <= choice.upgraded <= choice.layers <= 4
        best = max(
            sum(t for _, t in prices.weights[:u]) + sum(prices.recompute_us[:n]) + sum(prices.feedforward_us[:k])
            for u in range(3)
            for n in range(5)
            for k in range(n + 1)
            if sum(size for size, _ in prices.weights[:u]) + 4 * (n + k) <= available
        )
        assert choice.saved_us == best
        assert choice.saved_us >= prices.allocate(available, 4, 1).saved_us


@pytest.mark.parametrize("veto", [False, True])
def test_mixed_eager_retention_survives_graph_rejection(model, monkeypatch, veto):
    model._muse_decoder = True
    model._muse_graph_length = 8192
    model.config.text_config._attn_implementation = "flash_attention_2"
    args = SimpleNamespace(max_length=8192, per_device_train_batch_size=1)
    text = model.model.language_model
    text._muse_replay = SimpleNamespace(graphs={}, stream=None, calls=0, storage_bytes=lambda n: n)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 0)

    def vote(v, op):
        if op == dist.ReduceOp.MIN:
            assert v[-2] == 1 and -v[-3] > -v[2]
            if veto:
                v[-2] = 0

    monkeypatch.setattr(dist, "all_reduce", vote)
    prices = budget.Prices((), (10,) * 52, (6,) * 52)
    graph = budget.Prices((), (16,) * 52)
    retained, _ = budget.adapt(
        model, args, SimpleNamespace(layer_recompute_bytes=8192 * 141204), (1, 8192, 2), (prices, graph)
    )
    choice = model._muse_eager
    assert (choice.upgraded == 0) == veto
    assert choice.layers > choice.upgraded
    assert sum(not layer.gradient_checkpointing for layer in retained) == choice.upgraded
    assert sum(layer._muse_keep_attention for layer in retained) == choice.layers - choice.upgraded
    assert all(layer.self_attn.sliding_window is None for layer in retained if not layer.gradient_checkpointing)
    cb = muse_memory.MuseMemoryCallback()
    cb.active, cb.trial, cb.steps = retained, [1], 3
    before = [(l.gradient_checkpointing, l._muse_keep_attention) for l in text.layers]
    assert model._muse_trial
    cb.on_step_begin(args, None, None, model)
    assert all(l._muse_capture for l in text.layers)
    cb.on_step_end(args, None, None, model)
    assert not cb.trial
    assert all(not l._muse_capture for l in text.layers)
    assert before == [(l.gradient_checkpointing, l._muse_keep_attention) for l in text.layers]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
