"""Cross-rank safety of the NVRTC layer: cooperative grids stay off DeepEP's SMs, and a module runs only where every rank passed its probe."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import backends
from halo.kernels.cuda_nvrtc import runtime, startup


def test_a_module_any_rank_rejected_is_dropped_everywhere(monkeypatch):
    device = torch.device("cuda", 0)
    experts, adamw = object(), object()
    monkeypatch.setattr(runtime, "_warmed_modules", {})
    monkeypatch.setattr(startup, "_probe", lambda _: {"experts": experts, "adamw": adamw})
    monkeypatch.setattr(startup, "cuda_nvrtc_enabled", lambda: True)
    votes = []

    def peer_min(values):
        votes.append(list(values))
        assert not runtime._warmed_modules
        return [1, 0]  # a peer failed its optimizer probe

    startup._warm.__wrapped__(device, peer_min)
    assert votes == [[1, 1]]
    assert runtime._warmed_modules == {("experts", device): experts}


def test_a_rank_that_skipped_the_probe_still_votes_once(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 0))
    monkeypatch.setattr(startup, "cuda_nvrtc_enabled", lambda: True)
    monkeypatch.setattr(runtime, "_warmed_modules", {})
    votes = []

    def peer_min(values):
        votes.append(list(values))
        return values

    startup._warm.cache_clear()
    try:
        startup.warm_experts(device, peer_min)
        startup.warm_experts(device, peer_min)  # every MoE layer calls it; only the first call votes
    finally:
        startup._warm.cache_clear()
    assert votes == [[0, 0]]


class _Driver:
    class CUdevice_attribute:  # noqa: N801 - mirrors cuda.bindings
        CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH = 0

    def __init__(self, cooperative=1):
        self.cooperative = cooperative

    def cuCtxGetDevice(self):  # noqa: N802
        return 0, 0

    def cuDeviceGetAttribute(self, attr, dev):  # noqa: N802
        return 0, self.cooperative

    def cuOccupancyMaxActiveBlocksPerMultiprocessor(self, fn, threads, smem):  # noqa: N802
        return 0, 4


def _module(monkeypatch, cooperative=1):
    module = object.__new__(runtime.Module)
    module.driver, module.device = _Driver(cooperative), torch.device("cuda", 0)
    module._functions, module._capacities = {"route": None}, {}
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=132))
    monkeypatch.setitem(runtime.ep_sms, 0, 0)
    return module


def test_cooperative_capacity_leaves_the_deepep_sms_free(monkeypatch):
    module = _module(monkeypatch)
    assert module.capacity("route", 256) == 4 * 132
    # The occupancy query is cached, the reservation is read on every call. The largest reservation holds.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    arena = backends._Arena(object(), ())
    arena.reserve_sms(24)
    arena.reserve_sms(20)
    assert module.capacity("route", 256) == 4 * (132 - 24)
    arena.reserve_sms(1000)
    assert module.capacity("route", 256) == 0
    arena._free()
    assert module.capacity("route", 256) == 4 * 132


def test_no_cooperative_launch_still_reports_zero(monkeypatch):
    module = _module(monkeypatch, cooperative=0)
    runtime.ep_sms[0] = 24
    assert module.capacity("route", 256) == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
