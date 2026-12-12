"""Device-only target masks, portable score derivatives and shared decoder input storage."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from halo.distributed.tensor_parallel.muse_glimmer import loss, replay, scores


def _entropy(x):
    return -(x.softmax(-1) * x.log_softmax(-1)).sum(-1)


def _rank(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        torch.manual_seed(71)
        h = torch.randn(2, 6, 8, requires_grad=True)
        w = torch.randn(12, 8, requires_grad=True)
        shard = DTensor.from_local(w.detach().chunk(2)[rank], mesh, (Shard(0),)).requires_grad_()
        for n in (0, 3, 10):
            targets = torch.arange(10)
            targets[n:] = -100
            denom = None if n else 7
            index = torch.arange(n) if n == len(targets) else None
            with (
                patch.object(torch.Tensor, "nonzero", side_effect=AssertionError),
                patch.object(torch.Tensor, "index_select", side_effect=AssertionError),
                patch.object(torch.Tensor, "item", side_effect=AssertionError),
            ):
                value, correct, entropy, count = loss.head_loss(
                    h, shard, (targets, index), 1, 2, denom, _entropy, tile=4
                )
            logits = (F.linear(h[:, :-1], w).reshape(-1, len(w)) / 2).tanh() * 2
            expected = F.cross_entropy(logits, targets, reduction="sum") / (n or denom)
            assert count == n
            assert torch.is_tensor(count) == (index is None)
            assert correct == (logits.argmax(-1) == targets).sum()
            torch.testing.assert_close(entropy, _entropy(logits)[:n].sum())
            torch.testing.assert_close(value, expected)
            dx, dw = torch.autograd.grad(value, (h, shard))
            hx, hw = torch.autograd.grad(expected, (h, w))
            torch.testing.assert_close(dx, hx)
            torch.testing.assert_close(dw.to_local(), hw.chunk(2)[rank])
    finally:
        dist.destroy_process_group()


def test_fixed_size_targets(tmp_path):
    assert loss.target_rows(torch.empty(1, 32, device="meta")) is None
    torch.multiprocessing.start_processes(_rank, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_portable_score_derivative(dtype):
    x = torch.randn(7, 113, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(83))
    labels = torch.tensor([0, 4, -100, 7, 112, -100, 12], dtype=dtype)
    observed, grad = scores._loss_and_grad(x, labels, labels.ne(-100))
    expected = F.cross_entropy(x.requires_grad_().float(), labels.long(), reduction="none")
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)
    torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), x)[0], rtol=0, atol=0)


def test_score_backend_selected_once_per_run(monkeypatch):
    device = torch.device("cuda:0")
    kernel = object()
    backend = SimpleNamespace(cross_entropy_fwd_out=kernel)
    monkeypatch.setitem(sys.modules, "quack.linear_cross_entropy", backend)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    caps = SimpleNamespace(supports_sm90_wgmma=True)
    scores.clear_score_cache()
    try:
        with patch.object(scores.DeviceCapabilities, "probe", return_value=caps) as probe:
            assert scores._quack_ce(device) is kernel
            assert scores._quack_ce(device) is kernel
            probe.assert_called_once_with(device)
            scores.clear_score_cache()
            caps.supports_sm90_wgmma = False
            assert scores._quack_ce(device) is None
    finally:
        scores.clear_score_cache()


def _layout(inputs):
    x, w = inputs
    y, dy, dx, dw = (torch.empty_like(x) for _ in range(4))

    def forward():
        y.copy_(x * w)

    def backward():
        dx.copy_(dy * w)
        dw.copy_(dy * x)

    return SimpleNamespace(
        inputs=inputs,
        fresh=True,
        saved=(),
        output=y,
        dy=dy,
        grads=(dx, dw),
        forward_graph=SimpleNamespace(replay=forward),
        backward_graph=SimpleNamespace(replay=backward),
    )


@pytest.mark.parametrize("op", [replay._Recompute, replay._Layer])
def test_sibling_layout_invalidates_staged_weights(op):
    x, w, z, u = [torch.randn(16, requires_grad=True) for _ in range(4)]
    first = _layout(replay.static_inputs((x, w), 2))
    with patch.object(torch, "_foreach_copy_", wraps=torch._foreach_copy_) as copy:
        a = op.apply(first, x, w)
        assert not copy.called
        second = _layout(replay.static_inputs((z, u), 2, first.inputs[1:]))
        b = op.apply(second, z, u)
        version = first.inputs[1]._version
        torch.testing.assert_close(torch.autograd.grad(b.sum(), (z, u)), (u, z))
        assert first.inputs[1]._version == version
        torch.testing.assert_close(torch.autograd.grad(a.sum(), (x, w)), (w, x))
        assert first.inputs[1]._version > version
    with torch.no_grad():
        w.add_(1)
    torch.testing.assert_close(op.apply(first, x, w), x * w)


@pytest.mark.parametrize("peers", [1, 2, 3])
def test_softcap_buffer_reuse_preserves_bf16_rounding(peers):
    raw = torch.randn(peers, 9, 71, dtype=torch.bfloat16)
    labels = torch.arange(9)
    labels[::3] = -100
    scale, cap = 0.875, 17.0
    x = raw.transpose(0, 1).reshape(9, -1)
    t = (x * scale / cap).tanh()
    _, grad = scores._loss_and_grad(t * cap, labels, labels.ne(-100))
    expected = torch.ops.aten.tanh_backward(grad * cap, t).div_(cap).mul_(scale)
    actual = scores.score_rows(raw[0] if peers == 1 else raw, labels, scale, cap, _entropy)[3]
    assert torch.equal(actual.reshape_as(raw), expected.reshape(9, peers, 71).transpose(0, 1))


def test_sealed_pair_uses_only_the_captured_layout(monkeypatch):
    cache = replay.DecoderReplay(19)
    cache.sealed = True
    x = torch.ones(1, 19, 2)
    layer = SimpleNamespace(self_attn=SimpleNamespace(sliding_window=3), _muse_segment=0, gradient_checkpointing=True)
    seen = []

    def run(key, fn, hidden, params, pos, kw, **options):
        seen.append((key, fn, params, pos, options))
        return hidden

    monkeypatch.setattr(cache, "run", run)
    for index in range(2):
        assert cache.pair(layer, None, x, (index,), (index,), {}) is x
    assert seen == [((3, 1, 3, 1), None, (0, 1), (0, 1), {"recompute": True, "layers": 2})]


def test_softcap_exchanges_both_layouts_and_keeps_ignored_rows_zero(monkeypatch):
    calls = []

    def launch(name, grid, raw, grad, out, width, rows, peers, scale, cap):
        assert name == "softcap" and grid == (2, rows, peers)
        assert raw.shape == (peers, rows, width * 8)
        t = (raw.transpose(0, 1).reshape(rows, -1) * scale / cap).tanh()
        calls.append(grad is not None)
        if grad is None:
            out.copy_(t * cap)
        else:
            g = torch.ops.aten.tanh_backward(grad * cap, t) / cap * scale
            out.copy_(g.view(rows, peers, -1).transpose(0, 1))

    raw = torch.randn(2, 3, 2056, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(42))
    labels = torch.tensor([1, -100, 4084])
    args = raw, labels, 0.19611613513818404, 20.0, _entropy
    expected = scores.score_rows(*args)
    monkeypatch.setattr(scores, "module", lambda *args: SimpleNamespace(launch=launch))
    actual = scores.score_rows(*args)
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    assert (actual[-1][:, 1] == 0).all()
    assert scores.softcap(raw[:, :, :-1].contiguous(), 1.0, 20.0) is None
    assert scores.softcap(raw.transpose(0, 1), 1.0, 20.0) is None
    assert calls == [False, True]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
