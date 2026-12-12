"""CPU checks for Qwen graph admission and copy ownership, with CUDA scheduling replaced by callbacks."""

from collections import Counter
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from halo.kernels import qwen35_replay_graph as replay
from halo.kernels import qwen35_router_graph as router
from halo.models import qwen35_trunk_graph as trunk
from halo.runtime.device_caps import Memory


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("tokens", [768, 1024, 2048, 4096, 4097, 6144, 12000, 20000])
def test_router_admission_and_owner_stream(monkeypatch, tokens, wide):
    hidden = torch.empty((tokens, 2048), device="meta", dtype=torch.bfloat16)
    w = torch.empty((256, 2048), device="meta")
    bias = torch.empty((256,), device="meta")
    args = hidden, w, bias, 8
    pool = router.RouterGraphPool()
    owner = object()
    monkeypatch.setenv("HALO_OPT_HF_WIDE_GRAPH", str(int(wide)))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: owner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "highest")
    monkeypatch.setattr(router, "_CapturedRouter", lambda *args: SimpleNamespace(stream=owner, replay=lambda xs: xs))
    assert pool.run(*args) is None
    with torch.no_grad():
        if tokens == 4096 and wide:
            monkeypatch.setattr(router, "memory_snapshot", lambda: Memory(80 << 30, 4 << 30))
            assert pool.run(*args) is None
        monkeypatch.setattr(router, "memory_snapshot", lambda: Memory(80 << 30, 5 << 30))
        result = pool.run(*args)
        if tokens * 15552 + w.nbytes + bias.nbytes <= (256 if wide else 128) << 20:
            assert result[0] is hidden
            assert pool.run(*args)[0] is hidden
            monkeypatch.setattr(torch.cuda, "current_stream", object)
            assert pool.run(*args) is None
        else:
            assert result is None
            assert not pool.entries


@pytest.mark.parametrize("wide", [False, True])
def test_router_replay_uses_live_bias_and_keeps_selected_ids(monkeypatch, wide):
    monkeypatch.setenv("HALO_OPT_HF_WIDE_GRAPH", str(int(wide)))
    x = torch.eye(8, dtype=torch.bfloat16)
    w = torch.eye(8)
    bias = torch.zeros(8)
    args = x, w, bias
    capture = object.__new__(router._CapturedRouter)
    capture.inputs = tuple(torch.empty_like(t) for t in args)
    capture.outputs = tuple(torch.empty_like(t) for t in router._select(*args, 2))

    def produce():
        for target, data in zip(capture.outputs, router._select(*capture.inputs, 2), strict=True):
            target.copy_(data)

    capture.graph = SimpleNamespace(replay=produce)
    first = capture.replay(args)
    expected = router._select(*args, 2)
    bias[3] = 1
    w[3] = -1
    second = capture.replay(args)
    assert not torch.equal(first[0], second[0])
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, router._select(*args, 2), rtol=0, atol=0)


def test_copy_batches_preserve_layout_order_and_frozen_inputs(monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_WIDE_GRAPH", "1")
    calls = []
    copy = torch._foreach_copy_

    def observe(dest, src):
        assert len({x.dtype for x in dest + src}) == 1
        calls.append((src[0].dtype, len(src)))
        return copy(dest, src)

    monkeypatch.setattr(torch, "_foreach_copy_", observe)
    x = torch.arange(6.0).reshape(2, 3)
    low = x.bfloat16()
    inputs = (low, x, None, low[1], x.T, x[0], x[0].expand(2, 3))
    expected = tuple(t.clone() if t is not None else None for t in inputs)
    owned = replay.clone_graph_outputs(inputs)
    assert calls == [(torch.bfloat16, 2), (torch.float32, 3)]
    low.zero_()
    x.zero_()
    torch.testing.assert_close(owned, expected, rtol=0, atol=0, check_stride=True)


@pytest.mark.parametrize("wide", [False, True])
def test_graph_cotangents_and_repeated_backward(monkeypatch, wide):
    monkeypatch.setenv("HALO_OPT_HF_WIDE_GRAPH", str(int(wide)))
    owner = SimpleNamespace(wait_event=lambda event: None)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: owner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, requires_grad=True)
    w = torch.tensor([3.0, 4.0], requires_grad=True)
    bias = torch.tensor([5.0, 6.0], requires_grad=True)
    constant = torch.tensor([7.0, 8.0], dtype=torch.bfloat16)
    args = x, w, bias, constant
    xs = tuple(torch.empty_like(t) for t in args)
    ys = tuple(torch.empty_like(w) for _ in range(2))
    dys = tuple(torch.empty_like(w) for _ in range(2))
    dxs = tuple(torch.empty_like(t) if t.requires_grad else None for t in args)

    def produce():
        a, b, c, d = xs
        ys[0].copy_(a * b + c)
        ys[1].copy_(b + d)

    def consume():
        dxs[0].copy_(dys[0] * xs[1])
        dxs[1].copy_(dys[0] * xs[0] + dys[1])
        dxs[2].copy_(dys[0])

    pair = SimpleNamespace(
        xs=xs,
        ys=ys,
        dys=dys,
        dxs=dxs,
        forward_graph=SimpleNamespace(replay=produce),
        backward=SimpleNamespace(replay=consume),
        finished=SimpleNamespace(record=lambda: None),
        io_backward=(replay._bytes(dys), replay._bytes(dxs)),
    )
    cache = SimpleNamespace(lock=Lock(), stats=Counter())
    outputs = replay._Replay.apply(replay._Lease(pair, cache), *args)
    reference = (x * w + bias, w + constant)
    trainable = x, w, bias
    for i, retain in enumerate((True, False), 1):
        grads = (torch.full_like(w, i), torch.full_like(w, -i))
        result = torch.autograd.grad(outputs, trainable, grads, retain_graph=retain)
        expected = torch.autograd.grad(reference, trainable, grads, retain_graph=retain)
        for buf in (*ys, *dxs):
            if buf is not None:
                buf.zero_()
        torch.testing.assert_close(outputs, reference, rtol=0, atol=0)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert cache.stats["backward"] == 2


def test_gdn_policy_rejects_reuse_across_kernel_switches(monkeypatch):
    class Norm(torch.nn.Module):
        forward = trunk.qwen35_rmsnorm_forward
        variance_epsilon = 1e-6
        weight = torch.ones(1)

    class FusedRMSNormGated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    class Gdn(torch.nn.Module):
        def forward(self):
            pass

    body = object()
    Gdn.forward._halo_rectangular_body = lambda: body
    gdn = Gdn()
    for attr in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
        setattr(gdn, attr, torch.nn.Linear(1, 1, bias=False))
    gdn.conv1d = torch.nn.Conv1d(1, 1, 1, bias=False)
    gdn.norm = FusedRMSNormGated()
    gdn.A_log = gdn.dt_bias = torch.zeros(1)
    gdn.head_k_dim = gdn.head_v_dim = gdn.key_dim = gdn.value_dim = 1
    gdn.activation = "silu"
    layer = SimpleNamespace(linear_attn=gdn, input_layernorm=Norm(), post_attention_layernorm=Norm())
    monkeypatch.setattr(trunk.decoder_replay_graphs, "run", lambda policy, *args, **kwargs: policy)
    policies = set()
    for rms in ("0", "1"):
        for fusion in ("0", "1"):
            monkeypatch.setenv("HALO_OPT_HF_QUACK_RMS", rms)
            monkeypatch.setenv("HALO_OPT_HF_GDN_FUSION", fusion)
            policies.add(trunk._rectangular_replay(layer, torch.ones(1, 2, 1), False))
    assert len(policies) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
