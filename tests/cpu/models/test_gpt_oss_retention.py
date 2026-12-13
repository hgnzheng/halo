"""CPU arithmetic for GPT-OSS-20B's 24 layers, four routes and eight expert ranks."""

from types import SimpleNamespace

import pytest

from halo.callbacks import gpt_oss_memory as memory
from halo.runtime.device_caps import Memory

GIB = 1 << 30
# H100 screening logs at 37d0d009: retained at startup, allocator ceiling
# at replan, and largest peak among all eight ranks at that replan.
SHAPES = (
    (1024, 1, 24, 72.78, 29188137984),
    (1024, 8, 24, 72.28, 53552983040),
    (2048, 4, 24, 72.28, 53371763712),
    (4096, 2, 24, 72.28, 53350833152),
    (8192, 1, 24, 72.28, 53514957824),
    (16384, 1, 14, 71.72, 64015255040),
    (32768, 1, 3, 70.58, 67701480448),
)


@pytest.mark.parametrize("seq,batch,baseline_count,h100_ceiling,h100_peak", SHAPES)
@pytest.mark.parametrize(
    "gib,long16,long32",
    [(79.22, (14, 14), (3, 2)), (141, (24, 24), (15, 16)), (180, (24, 24), (23, 24)), (96, (21, 22), (6, 6))],
    ids=["H100", "H200", "B200", "SM120"],
)
def test_direct_layers(seq, batch, baseline_count, h100_ceiling, h100_peak, gib, long16, long32):
    tokens = seq * batch
    total = round(gib * GIB)
    resident = 15 * GIB
    # Common allocator scenario. Calibrate external allocations to the H100
    # receipts. The other profiles are arithmetic fixtures, without GPU measurements.
    cold = Memory(total, total - round(2.209 * GIB)).ceiling
    initial = memory.retained_layers(tokens, 24, cold, resident, pending=4 * GIB)
    external = round((79.22 * 0.95 - h100_ceiling) * GIB)
    ceiling = Memory(total, total - external).ceiling
    # For the synthetic devices, add one copy of each layer's four routed
    # BF16 matrices at uniform routing to the H100 starting peak.
    routed = tokens * 4 * (4 * 2880 * 2)
    peak = h100_peak + (initial - baseline_count) * routed
    count = memory.retained_layers(tokens, 24, ceiling, resident, peak=peak, previous=initial)
    expected = {16384: long16, 32768: long32}.get(tokens, (24, 24))
    assert (initial, count) == expected
    workspace = tokens * 256 * 1024
    assert resident + 4 * GIB + workspace + tokens * 1024 * (24 * 40 + initial * 156) <= cold
    if count > initial:
        # Sixfold routing costs five additional sets of routed matrices per
        # newly direct layer, over the startup estimate for a uniform rank.
        assert peak + workspace + (count - initial) * (tokens * 156 * 1024 + 5 * routed) <= ceiling


def test_sixfold_growth_boundary():
    tokens = 16384
    previous = 8
    workspace = tokens * 256 * 1024
    marginal = tokens * (156 * 1024 + 5 * 4 * 4 * 2880 * 2)
    ceiling = 130 * GIB
    for spare, expected in ((marginal - 1, 8), (marginal, 9), (2 * marginal, 10)):
        peak = ceiling - workspace - spare
        assert memory.retained_layers(tokens, 24, ceiling, 15 * GIB, peak=peak, previous=previous) == expected
    assert memory.retained_layers(tokens, 24, ceiling, 15 * GIB, peak=ceiling, previous=previous) == 0


def test_peer_pressure_rollback_survives_replan(monkeypatch):
    layers = [SimpleNamespace(_gradient_checkpointing_func=SimpleNamespace(_ep_scoped=True)) for _ in range(24)]
    model = SimpleNamespace(config=SimpleNamespace(), parameters=lambda: ())
    monkeypatch.setattr(memory, "plan_layers", lambda model: layers)
    monkeypatch.setattr(memory, "memory_snapshot", lambda: Memory(80 * GIB, 80 * GIB))
    monkeypatch.setattr(memory.torch.cuda, "memory_allocated", lambda: 15 * GIB)
    monkeypatch.setattr(memory.torch.cuda, "max_memory_allocated", lambda: 30 * GIB)
    callback = memory.GptOssMemory(8192)
    callback.on_train_begin(None, None, None, model)
    assert callback.retained == 24
    # A peer exhausted its reserve after the first complete optimizer step.
    monkeypatch.setattr(memory, "rank_min", lambda limits: [0])
    callback.on_step_end(None, None, None, model)
    assert all(layer.gradient_checkpointing for layer in layers)
    monkeypatch.setattr(memory, "rank_min", lambda limits: limits)
    callback.on_step_end(None, None, None, model)
    assert callback.retained == 0
    assert all(layer.gradient_checkpointing for layer in layers)
    callback.on_train_begin(None, None, None, model)
    assert callback.retained == 24


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
