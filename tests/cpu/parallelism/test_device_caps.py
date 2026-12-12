"""CPU-only device policy, allocator accounting and two-rank exchange checks."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.callbacks.gpt_oss_memory import retained_layers
from halo.distributed.expert_parallel.deepep.collective_ep import CollectiveEP
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.kernels.grouped_mm import segmented_product
from halo.runtime.consensus import rank_min
from halo.runtime.device_caps import Memory, device_caps, memory_snapshot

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
    torch.multiprocessing.start_processes(
        _exchange, args=((tmp_path / "store").as_uri(),), nprocs=2, start_method="fork"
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

    resident = memory.total // 5
    keep = retained_layers(8192, 24, memory.ceiling, resident, pending=memory.total // 5)
    assert 0 < keep <= 24
    monkeypatch.setenv(KEY, profile(sm, sms, gib, peer, free_bytes=memory.reserve))
    assert retained_layers(8192, 24, memory_snapshot().ceiling, resident) == 0
    assert retained_layers(8192, 24, memory.ceiling, resident, peak=memory.ceiling, previous=keep) < keep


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


def test_segmented_from_transport_counts():
    # No device offset read or scalar conversion is needed, even with empty experts.
    x = torch.randn(7, 4)
    w = torch.randn(3, 4, 6)
    grad = torch.randn(7, 6)
    for a, b in ((x, w), (x.T, grad)):
        ref = segmented_product(a, b, torch.tensor([2, 2, 7]))
        torch.testing.assert_close(segmented_product(a, b, None, counts=(2, 0, 5)), ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
