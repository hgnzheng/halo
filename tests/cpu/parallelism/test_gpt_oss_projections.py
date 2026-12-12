"""Check the completion loss, dispatch contract and two interleaved bank gradients on CPU."""

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep import backends, dispatcher
from halo.kernels.lowp import routed_fp8
from halo.models.families.gpt_oss_sft import collate_targets, completion_loss
from halo.models.gradient_checkpointing import RecomputeScope


@pytest.mark.parametrize("n", [0, 1, 8, 9, 15])
def test_completion_loss(n):
    x = torch.randn(2, 9, 16, requires_grad=True)
    weight = torch.randn(32, 16, requires_grad=True)
    labels = torch.randint(32, (2, 9))
    labels[:, 1:].masked_fill_(torch.arange(16).view(2, 8) >= n, -100)
    idx = collate_targets(lambda data: data, {"labels": labels})["_gpt_target_rows"]
    loss, (correct, entropy, count) = completion_loss(x, weight, labels, idx, 23)
    logits = F.linear(x[:, :-1], weight).reshape(-1, 32)
    targets = labels[:, 1:].reshape(-1)
    ref = F.cross_entropy(logits, targets, reduction="sum") / 23
    assert count == n and correct == (logits.argmax(-1) == targets).sum()
    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(entropy, -(logits[idx].softmax(-1) * logits[idx].log_softmax(-1)).sum())
    torch.testing.assert_close(torch.autograd.grad(loss, (x, weight)), torch.autograd.grad(ref, (x, weight)))


@pytest.mark.parametrize("fp8", [False, True])
def test_transport(monkeypatch, fp8):
    x = torch.randn(5, 2880, dtype=torch.bfloat16)
    idx = torch.zeros(5, 4, dtype=torch.long)
    w = torch.rand(5, 4)
    payload = torch.zeros(5, 2944, dtype=torch.float8_e4m3fn), torch.ones(5, 23)
    monkeypatch.setattr(backends, "pack_rows", lambda _x: payload)
    monkeypatch.setattr(backends, "unpack_rows", lambda pair, h: x)

    class Buffer:
        def get_dispatch_layout(self, ids, experts):
            assert ids is idx and experts == 32
            return (None,) * 5

        def dispatch(self, x, **kw):
            assert (x is payload) == fp8
            assert kw.get("expert_alignment", 1) == (128 if fp8 else 1)
            return x, idx, w, [128 if fp8 else 5, 0, 0, 0], "handle", None

    backend = SimpleNamespace(buffer=Buffer(), fp8_dispatch=fp8, _d=SimpleNamespace(num_experts=32, hidden_dim=2880))
    proxy, _, _, handle, received = backends._LegacyBackend.dispatch_forward(backend, x, idx, w)
    assert proxy is x and handle == "handle"
    if fp8:
        assert received.data is payload[0] and received.scales is payload[1] and received.counts[0] == 128
    else:
        assert received == (5, 0, 0, 0)


def test_interleaved_pair(monkeypatch):
    x = torch.randn(4, 6, requires_grad=True)
    g, u = [torch.randn(2, 6, 4, requires_grad=True) for _ in range(2)]
    ids = torch.tensor([0, 0, 1, 1])
    monkeypatch.setattr(routed_fp8, "_product", lambda q, s, bank, groups: torch.einsum("nk,nok->no", q, bank[groups]))

    def grads(x, w, dy, *args):
        dx = torch.einsum("no,nko->nk", dy, w[ids])
        dw = torch.stack([x[ids == i].T @ dy[ids == i] for i in range(2)])
        return dx, dw

    monkeypatch.setattr(routed_fp8, "grouped_mm_grads", grads)
    actual = routed_fp8._GateUp.apply(x, g, u, torch.tensor([2, 4]), ids, x, None)
    ref = tuple(torch.einsum("nk,nko->no", x, weight[ids]) for weight in (g, u))
    assert actual[0].stride(1) == 2
    torch.testing.assert_close(actual, ref)
    dy = tuple(torch.randn_like(y) for y in actual)
    torch.testing.assert_close(torch.autograd.grad(actual, (x, g, u), dy), torch.autograd.grad(ref, (x, g, u), dy))


def test_fp8_checkpoint_keeps_only_wire_rows(monkeypatch):
    x = torch.randn(5, 32)
    ids = torch.zeros(5, 4, dtype=torch.long)
    weights = torch.rand(5, 4)
    owner = torch.nn.Identity()
    scope = RecomputeScope()
    wire = routed_fp8.Received((128, 0, 0, 0), x.to(torch.float8_e4m3fn), torch.ones(5, 1))
    calls = []

    def decode(pair, width):
        assert width == 32
        calls.append("decode")
        return pair[0].float() * pair[1]

    def dispatch_forward(hidden, experts, scores):
        calls.append("dispatch")
        return decode((wire.data, wire.scales), 32), experts, scores, "handle", wire

    backend = SimpleNamespace(dispatch_forward=dispatch_forward)
    proxy = SimpleNamespace(backend=backend, hidden_dim=32, _noop=False, _ensure_buffer=lambda *args: None)
    monkeypatch.setattr(dispatcher, "unpack_rows", decode)
    monkeypatch.setattr(dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.long))
    dispatch = dispatcher.DeepEPDispatcher.dispatch
    with scope:
        rx, *_ = dispatch(proxy, x, ids, weights, owner=owner)
        ref = rx.clone()
        alias = weakref.ref(rx)
    del rx
    assert alias() is None
    with scope:
        replay, *_, received = dispatch(proxy, x, ids, weights, owner=owner)
        assert received is wire
        torch.testing.assert_close(replay, ref)
    assert calls == ["dispatch", "decode", "decode"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
