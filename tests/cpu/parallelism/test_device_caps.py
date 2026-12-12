"""CPU-only device policy, allocator accounting and two-rank exchange checks."""

import json
import os
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.collective_ep import CollectiveEP
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.entrypoints import qwen35_execution
from halo.entrypoints.qwen35_execution import configure_qwen35_execution
from halo.env import env_flag
from halo.kernels.grouped_mm import merge_expert_offsets, remember_segments, segmented_product
from halo.kernels.qwen35_replay_graph import segment_bytes, segment_graphs, segment_shape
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
    monkeypatch.delenv("HALO_CUDA_NVRTC", raising=False)
    probes = []
    monkeypatch.setattr(qwen35_execution, "warm_training", lambda vote: probes.append(sm) or True)
    caps = device_caps()
    memory = memory_snapshot()
    assert caps.portable and caps.hopper == (sm == 90) and caps.native_ep == peer
    assert memory.ceiling == memory.fresh == (gib - 4) * GIB
    assert 0 < caps.legacy_sms(256) < caps.legacy_sms(128) <= sms
    assert caps.legacy_sms(256) % 2 == caps.legacy_sms(128) % 2 == 0

    model = SimpleNamespace(
        model_type="qwen3_5_moe",
        hidden_size=2048,
        num_experts=256,
        moe_intermediate_size=512,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    parallel = SimpleNamespace(
        ep_group_size=8, ep_fp32_experts=True, use_grouped_gemm=True, tp_size=1, pp_size=1, cp_size=1, expert_tp_size=1
    )
    config = SimpleNamespace(
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        gradient_accumulation_steps=1,
        torch_compile=False,
        auto_find_batch_size=False,
    )
    for length, batch in ((832, 1), (896, 5)):
        config.max_length, config.per_device_train_batch_size = length, batch
        with ExitStack() as run:
            configure_qwen35_execution(run, model, parallel, config, full_text=True)
            assert env_flag("HALO_CUDA_NVRTC")
            assert env_flag("HALO_OPT_HF_SEGMENTS")
            assert env_flag("HALO_OPT_HF_TWO_CHUNK_EP") == (batch > 1)
            assert env_flag("HALO_OPT_HF_GDN_FUSION") == (batch == 1)
            assert not env_flag("HALO_OPT_HF_FP8_MOE")
            assert segment_graphs.pool_limit == memory.ceiling // 16
        assert segment_graphs.pool_limit is None
    assert probes == [sm, sm]
    assert "HALO_CUDA_NVRTC" not in os.environ
    monkeypatch.setenv("HALO_CUDA_NVRTC", "0")
    boundary = 2 * segment_bytes(1, 13171)
    assert segment_shape(1, 13171, boundary) and not segment_shape(1, 13171, boundary - 1)
    monkeypatch.setenv(KEY, profile(sm, sms, gib, peer, free_bytes=memory.reserve))
    with ExitStack() as run:
        configure_qwen35_execution(run, model, parallel, config, full_text=True)
        assert probes == [sm, sm]
        assert not env_flag("HALO_CUDA_NVRTC")
        assert not env_flag("HALO_OPT_HF_SEGMENTS")
        assert env_flag("HALO_OPT_HF_TWO_CHUNK_EP")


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


def test_segmented_products_reuse_dispatch_counts(monkeypatch):
    x = torch.arange(15).view(5, 3).float()
    w = torch.randn(3, 3, 4)
    first, second = torch.tensor([1, 1, 3]), torch.tensor([1, 1, 2])
    remember_segments(first, (1, 0, 2))
    remember_segments(second, (1, 0, 1))
    merged = merge_expert_offsets(first, second)
    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "tolist", lambda _: pytest.fail("read expert offsets"))
        assert torch.equal(segmented_product(x[:3], w, first), torch.cat([x[:1] @ w[0], x[1:3] @ w[2]]))
        assert torch.equal(segmented_product(x, w, merged), torch.cat([x[:2] @ w[0], x[2:] @ w[2]]))
        dw = segmented_product(x.T, torch.ones(5, 4), merged)
        assert not dw[1].any()
    merged[0] = 0
    assert torch.equal(segmented_product(x, w, merged), torch.cat([x[:2] @ w[1], x[2:] @ w[2]]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
