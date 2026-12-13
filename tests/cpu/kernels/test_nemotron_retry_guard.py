"""CPU tests for Nemotron reserved-aware SAC admission and all-rank allocator-retry shedding."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint

from halo.callbacks import nemotron_checkpointing as planner
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.nemotron_sac import STATE_ONLY
from halo.runtime.device_caps import DeviceCaps, Memory

GIB = 1 << 30
MIB = 1 << 20


def _build_policy(monkeypatch, shape, *, capability=(9, 0), capacity_gib=80, alloc_used, reserved_used, retries=0):
    caps = DeviceCaps(capability, 132, capability != (12, 0))
    total = capacity_gib * GIB
    # Model ~4 GiB non-PyTorch CUDA/NCCL overhead on realistic runs when reserved_used > 0.
    non_torch = min(4 * GIB, max(0, total - max(alloc_used, reserved_used)))
    free = max(0, total - reserved_used - non_torch)
    memory = Memory(total, free, reserved_used)
    state = {"alloc": alloc_used, "reserved": reserved_used, "retries": retries}

    monkeypatch.setattr(planner, "device_caps", lambda: caps)
    monkeypatch.setattr(planner, "memory_snapshot", lambda: memory)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: state["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: state["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda: {"num_alloc_retries": state["retries"]})
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    policy = planner.NemotronCheckpointing(shape)
    policy.on_train_begin(None, None, None)
    assert policy.profile
    event = SimpleNamespace(elapsed_time=lambda end: end)
    tokens = shape[0] * shape[1]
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
        total_ms, times = {
            "mamba": (1.60, {"projection": 0.08, "norm": 0.014, "state": 1.25}),
            "moe": (0.45, {"up": 0.13, "down": 0.12}),
            "attention": (0.20, {"projection": 0.08, "attention": 0.15}),
        }[kind]
        policy.samples[i] = (tokens * 72 * 1024, event, total_ms, {k: [(event, v)] for k, v in times.items()})
    return policy, memory, state


def test_32k_zero_cache_when_reserved_hits_ceiling(monkeypatch):
    # Matches observed H100 32k×1 step-2 failure regime: ~5.7 GiB allocated headroom,
    # while peak_reserved is already at/above the safety ceiling.
    policy, memory, _ = _build_policy(
        monkeypatch,
        (1, 32768),
        capacity_gib=80,
        alloc_used=66 * GIB,
        reserved_used=73 * GIB,
    )
    assert memory.remaining(66 * GIB) > 5 * GIB
    assert memory.remaining(73 * GIB) == 0
    policy.steps = 2
    policy.on_step_end(None, None, None)
    assert policy.budget == 0
    assert not policy.overlap
    assert all(m in (0, 1) for m in policy.modes)
    for layer, original in policy.original.items():
        assert layer._gradient_checkpointing_func is original
    policy.on_train_end(None, None, None)


def test_32k_smooth_cap_when_reserved_near_ceiling(monkeypatch):
    # Even if peak_reserved sits 0.5 GiB below ceiling (avoiding a discontinuous cliff),
    # step-2 SAC budget is capped at 2 * reserved_headroom = 1.0 GiB instead of 5.7+ GiB.
    policy, memory, state = _build_policy(
        monkeypatch,
        (1, 32768),
        capacity_gib=80,
        alloc_used=66 * GIB,
        reserved_used=71 * GIB + 512 * MIB,
    )
    res_hr = memory.remaining(state["reserved"])
    assert res_hr == 512 * MIB
    assert memory.remaining(state["alloc"]) == 6 * GIB
    policy.steps = 2
    policy.on_step_end(None, None, None)
    assert policy.budget == 2 * res_hr == 1 * GIB
    # If even that 1 GiB causes 1 retry on step 3, step 3 sheds cleanly to 0.
    state["retries"] = 1
    policy.steps = 3
    policy.on_step_end(None, None, None)
    assert policy.budget == 0
    assert not policy.overlap
    policy.on_train_end(None, None, None)


@pytest.mark.parametrize(
    "shape,alloc_gib,reserved_gib",
    [
        ((1, 8192), 38, 46),
        ((1, 16384), 47, 59),
    ],
)
def test_zero_retry_shapes_keep_full_budget_and_never_replan(monkeypatch, shape, alloc_gib, reserved_gib):
    policy, memory, _ = _build_policy(
        monkeypatch,
        shape,
        capacity_gib=80,
        alloc_used=alloc_gib * GIB,
        reserved_used=reserved_gib * GIB,
    )
    calls = []
    real_plan = planner.plan_caches

    def tracked(*args, **kwargs):
        calls.append((policy.steps, args[3]))
        return real_plan(*args, **kwargs)

    monkeypatch.setattr(planner, "plan_caches", tracked)
    expected = memory.remaining(alloc_gib * GIB)
    policy.steps = 2
    policy.on_step_end(None, None, None)
    assert policy.budget == expected
    initial_modes = policy.modes
    assert len(calls) == 1
    for step in (3, 4, 5, 6, 7, 8, 12):
        policy.steps = step
        policy.on_step_end(None, None, None)
        assert policy.budget == expected
        assert policy.modes == initial_modes
    assert len(calls) == 1
    policy.on_train_end(None, None, None)


def test_retry_shedding_warmup_steps_3_to_5_preserves_state_only(monkeypatch):
    # Simulates 2k×12 (24k tokens): ample allocated headroom (~10 GiB), moderate reserved gap,
    # then retries hit on steps 3 and 4 before stabilizing at 0 on step 5.
    policy, _, state = _build_policy(
        monkeypatch,
        (12, 2048),
        capacity_gib=80,
        alloc_used=62 * GIB,
        reserved_used=67 * GIB,
    )
    policy.steps = 2
    policy.on_step_end(None, None, None)
    b2 = policy.budget
    assert b2 == 10 * GIB
    assert policy.modes.count(STATE_ONLY) == 23

    # Step 3: 3 retries -> sheds >= 25% of used budget, keeps high-ROI state-only caches.
    state["retries"] = 3
    policy.steps = 3
    policy.on_step_end(None, None, None)
    b3 = policy.budget
    assert 0 < b3 < b2
    assert policy.modes.count(STATE_ONLY) > 0

    # Step 4: 1 more retry -> sheds another step monotonically, still preserving state-only caches.
    state["retries"] = 4
    policy.steps = 4
    policy.on_step_end(None, None, None)
    b4 = policy.budget
    assert 0 < b4 < b3
    assert policy.modes.count(STATE_ONLY) > 0

    # Step 5: 0 new retries -> stops shedding before measured window (steps 6-25).
    policy.steps = 5
    policy.on_step_end(None, None, None)
    assert policy.budget == b4

    # Step 8: if retries return later and persist down to 0, drops budget and overlap cleanly.
    policy.overlap = True
    for step in (8, 12, 16, 20):
        if policy.budget == 0:
            break
        state["retries"] += 2
        policy.steps = step
        policy.on_step_end(None, None, None)
    assert policy.budget == 0
    assert not policy.overlap
    policy.on_train_end(None, None, None)


def _two_rank_retry_worker(rank, uri):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=uri)
    try:
        mp = pytest.MonkeyPatch()
        try:
            policy, _, state = _build_policy(
                mp,
                (12, 2048),
                capacity_gib=80,
                alloc_used=62 * GIB,
                reserved_used=67 * GIB,
                retries=0,
            )
            policy.steps = 2
            policy.on_step_end(None, None, None)
            b2 = policy.budget
            assert b2 == 10 * GIB

            # Only rank 1 hits allocator retries on step 3; rank 0 sees 0 retries.
            if rank == 1:
                state["retries"] = 2
            policy.steps = 3
            policy.on_step_end(None, None, None)
            # Both ranks must synchronize to the exact same reduced budget and modes.
            assert 0 < policy.budget < b2
            assert policy.modes.count(STATE_ONLY) > 0
            agreed = [None, None]
            dist.all_gather_object(agreed, (policy.budget, policy.modes))
            assert agreed[0] == agreed[1]
            policy.on_train_end(None, None, None)
        finally:
            mp.undo()
    finally:
        dist.destroy_process_group()


def test_all_rank_retry_consensus_gloo(tmp_path):
    torch.multiprocessing.start_processes(
        _two_rank_retry_worker,
        args=((tmp_path / "retry_store").as_uri(),),
        nprocs=2,
        start_method="fork",
    )


@pytest.mark.parametrize(
    "sm,capacity_gib",
    [
        ((9, 0), 80),  # H100 80G
        ((9, 0), 141),  # H200 141G
        ((10, 0), 180),  # B200 180G
        ((10, 3), 268),  # B300 268G
        ((12, 0), 96),  # SM120 96G
    ],
)
def test_multi_arch_reserved_and_shedding_ceilings(monkeypatch, sm, capacity_gib):
    # Reserve is min(total // 20, 4 GiB) -> 4 GiB on all five architectures.
    # Place alloc 10 GiB below ceiling and reserved 6 GiB below ceiling so 2 * res_hr >= alloc_hr.
    # Note: _build_policy uses 4 GiB non-torch overhead when available.
    ceiling = (capacity_gib - 4) * GIB - min((capacity_gib * GIB) // 20, 4 * GIB)
    policy, memory, state = _build_policy(
        monkeypatch,
        (1, 16384),
        capability=sm,
        capacity_gib=capacity_gib,
        alloc_used=ceiling - 10 * GIB,
        reserved_used=ceiling - 6 * GIB,
    )
    assert memory.ceiling == ceiling
    policy.steps = 2
    policy.on_step_end(None, None, None)
    assert policy.budget == 10 * GIB

    state["retries"] = 2
    policy.steps = 3
    policy.on_step_end(None, None, None)
    assert 0 < policy.budget < 10 * GIB

    # Verify zero-cache safety gate when reserved hits ceiling on any architecture.
    policy.on_train_end(None, None, None)
    policy2, _, _ = _build_policy(
        monkeypatch,
        (1, 32768),
        capability=sm,
        capacity_gib=capacity_gib,
        alloc_used=ceiling - 5 * GIB,
        reserved_used=ceiling,
    )
    policy2.steps = 2
    policy2.on_step_end(None, None, None)
    assert policy2.budget == 0
    assert not policy2.overlap
    policy2.on_train_end(None, None, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
