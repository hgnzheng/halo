"""CPU-only device policy, allocator accounting and two-rank exchange checks."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep import backends
from halo.distributed.expert_parallel.deepep.collective_ep import CollectiveEP
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.kernels.gemma4_retention import plan_retention
from halo.kernels.grouped_mm import segmented_product
from halo.kernels.lowp.gemma4_dense import GemmaDenseLinear
from halo.kernels.lowp.gemma4_expert_fp8 import static_expert_bytes
from halo.runtime.consensus import rank_min
from halo.runtime.device_caps import Memory, device_caps, memory_snapshot
from halo.trainers.parallelism.gemma4_activations import activation_plan

GIB = 1 << 30
KEY = "HALO_HARDWARE_CAPS_OVERRIDE"
PROFILES = [
    (90, 132, 80, True),
    (90, 132, 141, True),
    (100, 148, 180, True),
    (103, 160, 288, True),
    (120, 188, 96, False),
]


def profile(sm, sms, gib, peer, **kwargs):
    return json.dumps(dict(sm=sm, sms=sms, p2p=peer, total_bytes=gib * GIB, **kwargs))


def test_deepep_initialization_error_selects_collectives(monkeypatch):
    def unavailable():
        raise RuntimeError("DeepEP initialization failed")

    monkeypatch.setattr(backends, "deep_ep", unavailable)
    monkeypatch.setenv(KEY, profile(*PROFILES[0]))
    cfg = SimpleNamespace(dispatch_ep_group=None, ep_size=2, spans_domains=False, ep_buffer_backend="auto")
    dispatcher = DeepEPDispatcher(cfg, 4, 3)
    assert isinstance(dispatcher.backend, CollectiveEP)
    assert not dispatcher.hopper_ep


def test_live_constraints():
    assert Memory(1000, 950, fraction=0.63).ceiling == 630
    for inactive in (0, 40, 99):
        memory = Memory(1000, 501, 99, inactive)
        assert memory.reserve == 50
        assert memory.ceiling == 550
        assert memory.remaining(260, 70) == 220
        assert memory.fresh == 451
    assert Memory(1000, 50, 400).fresh == 0
    assert Memory(1000, 0, 49, 1).ceiling == 0
    assert Memory(1000, 900, 200).ceiling == 950
    assert Memory(1000, 700, 300, fraction=0.25).fresh == 0


def _exchange(rank, uri):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=uri)
    try:
        os.environ[KEY] = profile(*PROFILES[-1 if rank else 2])
        assert rank_min([memory_snapshot().ceiling])[0] == 92 * GIB
        cfg = SimpleNamespace(dispatch_ep_group=dist.group.WORLD, ep_size=2, spans_domains=False)
        dispatcher = DeepEPDispatcher(cfg, 4, 3)
        assert isinstance(dispatcher.backend, CollectiveEP)
        for skew in (False, True):
            ids = torch.tensor([[0, 1], [1, 3], [2, 0]])[: 3 - rank]
            if skew:
                ids[:] = torch.tensor([0, 1])
            x = torch.arange(ids.size(0) * 3, dtype=torch.bfloat16).view(-1, 3).add(rank).requires_grad_()
            w = torch.tensor([[0.25, 0.5]]).repeat(len(x), 1).requires_grad_()
            owner = torch.nn.Module()
            rx, ri, rw, handle, counts = dispatcher.dispatch(x, ids, w, owner=owner)
            assert tuple(counts) == tuple(int((ri == e).sum()) for e in range(2))
            if skew and rank:
                assert not len(rx)
            factors = torch.where(ri >= 0, ri + 1 + rank * 2, 0)
            local = rx * (rw * factors).sum(1, keepdim=True).bfloat16()
            y = dispatcher.combine(local, rw, handle, owner=owner)
            y.sum().backward()
            scales = ((ids + 1) * w.detach()).sum(1, keepdim=True).bfloat16()
            assert torch.equal(y, x * scales)
            assert torch.equal(x.grad, scales.expand_as(x))
            assert torch.equal(w.grad, (ids + 1) * x.detach().float().sum(1, keepdim=True))
        dispatcher.destroy()
    finally:
        dist.destroy_process_group()


def test_collective_veto_and_reverse_exchange(tmp_path):
    # Earlier DTensor tests can start autograd threads that a fork cannot inherit.
    torch.multiprocessing.start_processes(
        _exchange, args=((tmp_path / "store").as_uri(),), nprocs=2, start_method="spawn"
    )


@pytest.mark.parametrize("sm,sms,gib,peer", PROFILES)
def test_policy(monkeypatch, sm, sms, gib, peer):
    monkeypatch.setenv(KEY, profile(sm, sms, gib, peer))
    caps = device_caps()
    memory = memory_snapshot()
    assert caps.portable and caps.hopper == (sm == 90) and caps.native_ep == peer
    assert memory.ceiling == memory.fresh == (gib - 4) * GIB
    assert 0 < caps.legacy_sms(256) < caps.legacy_sms(128) <= sms
    assert caps.legacy_sms(256) % 2 == caps.legacy_sms(128) % 2 == 0

    limit = memory.ceiling
    cap = (limit // 16 // (32 << 10) - 2048) // 64
    assert static_expert_bytes(cap) <= limit // 16 < static_expert_bytes(cap + 1)
    assert activation_plan(1, cap, limit, fp8=True, static=True).static_tokens == cap
    assert not activation_plan(1, cap + 1, limit, fp8=True, static=True).static_tokens
    assert not activation_plan(1, cap, limit, static=True).static_tokens
    assert activation_plan(1, 11717, limit).retained >= activation_plan(1, 11717, limit // 2).retained
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    assert plan_retention("cuda", 9017, limit // 6, 1).output
    assert not plan_retention("cuda", 9017, limit // 6 + 1, 1).output
    if not caps.hopper:
        layer = GemmaDenseLinear(8, 4)
        layer.fp8 = True
        x = torch.rand(2, 8)
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
        assert torch.equal(layer(x), torch.nn.functional.linear(x, layer.weight, layer.bias))


def test_segmented_products_with_empty_expert():
    x = torch.arange(15).view(5, 3).bfloat16().requires_grad_()
    w = torch.randn(3, 3, 4, dtype=torch.bfloat16, requires_grad=True)
    ends = torch.tensor([2, 2, 5], dtype=torch.int32)
    y = segmented_product(x, w, ends)
    assert torch.equal(y, torch.cat([x[:2] @ w[0], x[2:] @ w[2]]))
    grad = torch.ones_like(y)
    dx, dw = torch.autograd.grad(y, (x, w), grad)
    assert torch.equal(dx, segmented_product(grad, w.transpose(1, 2), ends))
    assert torch.equal(dw, segmented_product(x.T, grad, ends))
    assert not dw[1].any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
