"""Memory admission, architecture dispatch and cross-rank timing under synthetic device profiles."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.hardware import DeviceCapabilities
from halo.runtime.adaptive_plan import compute_rank_min_budget, select_equal_memory_plan


@pytest.mark.parametrize(
    "major,minor,sm,size,p2p",
    [
        (9, 0, 132, 80, True),
        (9, 0, 132, 141, True),
        (10, 0, 148, 180, True),
        (10, 3, 148, 288, True),
        (12, 0, 188, 96, False),
    ],
    ids=["H100", "H200", "B200", "B300", "RTX-PRO-6000"],
)
def test_capabilities(monkeypatch, major, minor, sm, size, p2p):
    total = size * 10**9
    free = total * 3 // 4
    fields = {
        "sm_major": major,
        "sm_minor": minor,
        "sm_count": sm,
        "total_bytes": total,
        "free_bytes": free,
        "p2p_ok": p2p,
    }
    monkeypatch.setenv("HALO_HARDWARE_CAPS_OVERRIDE", json.dumps(fields))
    caps = DeviceCapabilities.probe()
    assert caps.is_hopper == caps.supports_sm90_wgmma == (major == 9)
    assert caps.is_blackwell_dc == (major == 10)
    assert caps.is_blackwell_ws == (major == 12)
    assert caps.p2p_ok == p2p and caps.supports_portable_bf16 and caps.sm_count == sm
    assert compute_rank_min_budget(caps.free_bytes, caps.total_bytes) == free - total // 10


def test_real_probe_with_missing_link(monkeypatch):
    monkeypatch.delenv("HALO_HARDWARE_CAPS_OVERRIDE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not DeviceCapabilities.probe().supports_portable_bf16
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    props = SimpleNamespace(major=10, minor=3, multi_processor_count=80)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: props)
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda d, p: p != 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (750, 1000))
    assert DeviceCapabilities.probe("cuda:2") == DeviceCapabilities(10, 3, 80, 1000, 750, False)

    def unavailable(*args):
        raise RuntimeError("peer access unavailable")

    monkeypatch.setattr(torch.cuda, "can_device_access_peer", unavailable)
    assert not DeviceCapabilities.probe("cuda:2").p2p_ok


@pytest.mark.parametrize(
    "bad", ["null", "{", '{"sm_major":9}', '{"sm_major":9,"sm_minor":0,"sm_count":1,"total_bytes":1,"free_bytes":2}']
)
def test_invalid_override(monkeypatch, bad):
    monkeypatch.setenv("HALO_HARDWARE_CAPS_OVERRIDE", bad)
    with pytest.raises(ValueError, match="CAPS_OVERRIDE"):
        DeviceCapabilities.probe()


@pytest.mark.parametrize("tokens", [768, 3072, 5120, 12288])
def test_equal_memory(tokens):
    def cost(retained):
        return 100.0 - min(retained // tokens, 48)

    def graph(retained):
        return cost(retained) - 5

    for pool, mode in [(tokens * 3, "graph"), (tokens * 5, "eager"), (tokens * 8, "eager")]:
        choice = select_equal_memory_plan(cost, graph, tokens * 32, graph_pool_bytes=pool)
        assert choice.mode == mode
        assert choice.retention_bytes == tokens * 32 - (pool if mode == "graph" else 0)
    assert select_equal_memory_plan(cost, lambda _: float("nan"), tokens).mode == "eager"
    assert (
        select_equal_memory_plan(cost, lambda _: pytest.fail("infeasible"), tokens, graph_pool_bytes=tokens).mode
        == "eager"
    )
    assert compute_rank_min_budget(50, 501) == 0
    assert compute_rank_min_budget(120, 101) == 90
    with pytest.raises(ValueError):
        compute_rank_min_budget(1, 10, -1)


def _worker(rank, path):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{path}")
    try:
        group = dist.group.WORLD
        assert compute_rank_min_budget([900, 90][rank], 1000, comm_group=group) == 0
        assert compute_rank_min_budget([900, 800][rank], 1000) == 700
        choice = select_equal_memory_plan(
            lambda b: b / 10,
            lambda b: b / 10 + rank * 35,
            [800, 700][rank],
            graph_pool_bytes=[100, 300][rank],
            comm_group=group,
        )
        assert (choice.mode, choice.retention_bytes, choice.graph_cost) == ("eager", 700, 75)
        veto = select_equal_memory_plan(lambda _: 9, lambda _: 1, [500, 10][rank], graph_pool_bytes=15)
        assert veto.mode == "eager" and veto.retention_bytes == 10
    finally:
        dist.destroy_process_group()


def test_two_rank_vote(tmp_path):
    torch.multiprocessing.spawn(_worker, (str(tmp_path / "pg"),), nprocs=2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
