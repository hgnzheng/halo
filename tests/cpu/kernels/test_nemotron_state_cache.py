"""Check state-only Mamba replay through the scoped checkpoint and the post-step planner."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.callbacks import nemotron_checkpointing as planner
from halo.kernels import nemotron_ssd as ssd
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.nemotron_sac import STATE_ONLY, mode, operator_checkpoint, replay_slot
from halo.runtime.device_caps import DeviceCaps, Memory
from tests.common.repo import probe_findings

MIB = 1 << 20


def _check_replay():
    torch.manual_seed(927)
    torch.set_num_threads(1)
    layer = torch.nn.Module()
    scoped = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))
    scans = []
    original = ssd._states

    def counted(k, v, meta, reverse):
        scans.append(reverse)
        return original(k, v, meta, reverse)

    def sample(*shape):
        return (torch.randn(shape) * 0.12).bfloat16().requires_grad_()

    ssd._states = counted
    for length, cuts in ((256, []), (391, [17, 128, 131, 277, 384]), (129, [43, 126])):
        x, dt = sample(1, length, 2, 64), sample(1, length, 2)
        a = torch.tensor([-0.015, -0.033], requires_grad=True)
        b, c = sample(1, length, 1, 128), sample(1, length, 1, 128)
        params = (
            x.detach().flatten(2).requires_grad_(),
            dt,
            a,
            b,
            c,
            torch.randn(2, requires_grad=True),
            torch.randn(2, requires_grad=True),
        )
        dy = torch.randn_like(x, dtype=torch.float32)
        ids = (torch.bucketize(torch.arange(length), torch.tensor(cuts), right=True) % 2)[None] if cuts else None
        batch = planner.ActivationBatch(layer, (1, 128 * ((length + 127) // 128)))
        for selected in (0, STATE_ONLY, 4):
            scans.clear()
            states = []

            def mixer(*inputs):
                assert mode.get() == selected
                assert replay_slot(layer, "projection", 1) is None
                assert replay_slot(layer, "normalized", 2) is None
                slot = replay_slot(ssd.tiled_chunk_scan, "state", 3)
                hidden, *rest = inputs
                y = ssd.tiled_chunk_scan(hidden.view_as(x), *rest, True, (0.0, 2.0), ids, slot)
                if slot is not None:
                    assert set(slot) == {"state"} and slot["state"].dtype == torch.float32
                    states.append(slot["state"])
                return y

            run = operator_checkpoint(scoped, layer, "mamba", selected, batch)
            out = run(mixer, *params)
            out.backward(dy)
            assert mode.get() == 0
            actual = (out.detach(), *(p.grad for p in params))
            for p in params:
                p.grad = None
            if selected == 0:
                assert scans == [False, False, False, True] and not states
                expected = actual
            else:
                assert scans == [False, True]
                assert len(states) == (2 if selected == STATE_ONLY else 1)
                assert states[0] is states[-1]
                for got, want in zip(actual, expected, strict=True):
                    assert torch.isfinite(got).all()
                    assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


def test_state_only_tiled_scan():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_nemotron_state_cache import _check_replay
_check_replay()
print("STATE_FINDINGS:")
"""
    assert probe_findings(script, "STATE_FINDINGS:") == []


def _profile(monkeypatch, capability, capacity, spare, length, *, veto=False):
    caps = DeviceCaps(capability, 120, capability != (12, 0))
    memory = Memory(capacity << 30, capacity << 30)
    monkeypatch.setattr(planner, "device_caps", lambda: caps)
    monkeypatch.setattr(planner, "memory_snapshot", lambda: memory)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: memory.ceiling - (spare << 30))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    policy = planner.NemotronCheckpointing((1, length))
    policy.on_train_begin(None, None, None)
    assert policy.profile
    event = SimpleNamespace(elapsed_time=lambda end: end)
    for i, kind in enumerate(["mamba"] * 23 + ["moe"] * 23 + ["attention"] * 6):
        layer = torch.nn.Module()
        layer.block_type = kind
        layer.config = SimpleNamespace(
            hidden_size=2688,
            head_dim=128,
            num_attention_heads=32,
            num_key_value_heads=2,
            num_experts_per_tok=6,
            moe_intermediate_size=1856,
            _attn_implementation="flash_attention_2",
        )
        layer.mixer = SimpleNamespace(
            in_proj=SimpleNamespace(out_features=10304),
            out_proj=SimpleNamespace(in_features=4096),
            num_heads=64,
            head_dim=64,
            ssm_state_size=128,
        )
        policy.original[layer] = scoped_checkpoint_func(checkpoint)
        total, times = {
            "mamba": (1.60, {"projection": 0.08, "norm": 0.014, "state": 1.25}),
            "moe": (0.45, {"up": 0.13, "down": 0.12}),
            "attention": (0.20, {"projection": 0.08, "attention": 0.15}),
        }[kind]
        policy.samples[i] = (length * 72 * 1024, event, total, {k: [(event, v)] for k, v in times.items()})

    def minimum(values):
        if veto and len(values) == 7 * len(policy.original):
            values[3] = 0
        return values

    monkeypatch.setattr(planner, "rank_min", minimum)
    policy.steps = 2
    policy.on_step_end(None, None, None)
    assert policy.budget == spare << 30
    return policy


@pytest.mark.parametrize("length", [8192, 16384, 32768])
@pytest.mark.parametrize(
    "sm,capacity,spare", [((9, 0), 80, 3), ((9, 0), 140, 5), ((10, 0), 180, 6), ((10, 3), 268, 8), ((12, 0), 96, 4)]
)
def test_constrained_plans(monkeypatch, length, sm, capacity, spare):
    policy = _profile(monkeypatch, sm, capacity, spare, length)
    old = [[choice for choice in row if choice[0] != STATE_ONLY] for row in policy.options]
    before = planner.choose_modes(old, policy.budget)
    charge = saving = 0
    for layer, row, selected, previous in zip(policy.original, policy.options, policy.modes, before, strict=True):
        costs = {m: (size, gain) for m, size, gain in row}
        if layer.block_type == "mamba":
            assert costs[STATE_ONLY] == (128 * MIB * length // 8192, 2500)
            assert costs[3][0] == 417 * MIB * length // 8192
        else:
            assert STATE_ONLY not in costs
        charge += costs[selected][0]
        saving += costs[selected][1] - costs[previous][1]

    def count(plan):
        return sum(
            layer.block_type == "mamba" and m in (3, 4, STATE_ONLY)
            for layer, m in zip(policy.original, plan, strict=True)
        )

    assert charge <= policy.budget and saving > 0
    assert count(before) < count(policy.modes) <= 23
    print(sm, capacity, spare, length, count(before), count(policy.modes), charge, saving)
    policy.on_train_end(None, None, None)


def test_missing_peer_event_and_full_coverage(monkeypatch):
    vetoed = _profile(monkeypatch, (9, 0), 80, 3, 8192, veto=True)
    assert {m for m, _, _ in vetoed.options[0]} == {0, 1, 2, 4}
    assert STATE_ONLY in vetoed.modes
    layer = next(iter(vetoed.original))
    assert planner.prices(layer, "mamba", (2, 129), 0)[STATE_ONLY] == 8 * MIB
    vetoed.on_train_end(None, None, None)
    calls = []
    choose = planner.choose_modes

    def counted(rows, budget):
        calls.append(budget)
        return choose(rows, budget)

    monkeypatch.setattr(planner, "choose_modes", counted)
    full = _profile(monkeypatch, (10, 0), 180, 64, 8192)
    assert calls == [full.budget]
    assert all(m in (3, 4) for layer, m in zip(full.original, full.modes, strict=True) if layer.block_type == "mamba")
    full.on_train_end(None, None, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
