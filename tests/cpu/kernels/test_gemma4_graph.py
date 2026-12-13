"""Graph admission and packed shared-MLP math without a CUDA device."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn

from halo.kernels import gemma4_graph as graph
from halo.kernels.fused_glu import GluCombine
from halo.kernels.lowp import gemma4_dense as dense


@pytest.mark.parametrize("shape", [(2, 1024), (4, 1024), (1, 0), (1, 512), (1, 4096), (1, 8192), (1024,)])
def test_graph_releases_slots_and_does_not_recapture(shape):
    pool = graph.DenseGraphPool()
    assert pool.for_shape((1, 1024, 2816)) is pool
    pool._slots[1] = object()
    assert pool.for_shape((*shape, 2816)) is None
    assert not pool._slots
    assert pool.for_shape((1, 1024, 2816)) is None


@pytest.mark.parametrize("rows", [768, 1024, 1536, 2048, 3072, 4096, 5120, 6144])
def test_graph_pool_bounds_for_real_geglu_shapes(rows):
    def tensor(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="meta")

    pool = graph.DenseGraphPool()
    pool.for_shape((1, rows, 2816))
    x = tensor(rows, 2816)
    gate = tensor(2112, 2816)
    up = tensor(2112, 2816)
    down = tensor(2816, 2112)
    gu = tensor(2, rows, 2112)
    with (
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch.object(graph, "memory_snapshot", return_value=MagicMock(ceiling=60 * 2**30)),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.current_stream") as stream,
        patch.object(graph, "_DenseGraph") as slot,
    ):
        pool.run(dense._mlp_forward, x, gate, up, down)
        pool.run(dense._mlp_backward, x, x, gate, up, down, gu)
        assert len(pool._slots) == 2
        assert pool._charged <= graph.GRAPH_BUDGET
        assert pool.captures == pool.replays == 2
        stream.return_value.cuda_stream = 9
        assert pool.run(lambda a: a, x) is x
        assert slot.call_count == 2


def test_budget_and_pressure_skip_capture():
    x = torch.empty(1, device="meta")
    large = torch.empty((2048, 65537), dtype=torch.bfloat16, device="meta")
    pool = graph.DenseGraphPool()
    pool.for_shape((1, 1024, 2816))
    with (
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch("torch.cuda.current_stream"),
        patch.object(graph, "memory_snapshot", return_value=MagicMock(ceiling=60 * 2**30)),
        patch("torch.cuda.memory_reserved", return_value=61 * 2**30) as reserved,
        patch.object(graph, "_DenseGraph") as slot,
    ):
        assert pool.run(lambda a: a, large) is large
        reserved.assert_not_called()
        assert pool.run(lambda a: a, x) is x
        assert pool.for_shape((1, 1024, 2816)) is None
        slot.assert_not_called()
        pool = graph.DenseGraphPool()
        pool.for_shape((1, 1024, 2816))
        reserved.side_effect = (0, graph.GRAPH_BUDGET + 1)
        assert pool.run(lambda a: a, x) is x
        assert pool.for_shape((1, 1024, 2816)) is None
        assert not pool._slots
        slot.assert_called_once()


@pytest.mark.parametrize("stage", ["capture", "replay"])
def test_graph_oom_falls_back_once(stage):
    pool = graph.DenseGraphPool()
    pool.for_shape((1, 700, 2816))
    x = torch.randn(4, 3)
    with (
        patch("torch.cuda.current_stream"),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch.object(graph, "memory_snapshot", return_value=MagicMock(ceiling=60 * 2**30)),
        patch.object(graph, "_DenseGraph") as slot,
    ):
        if stage == "capture":
            slot.side_effect = torch.OutOfMemoryError()
        else:
            slot.return_value.replay.side_effect = torch.OutOfMemoryError()
        for _ in range(2):
            assert torch.equal(pool.run(torch.neg, x), -x)
        slot.assert_called_once()
        assert not pool._slots and pool._disabled and pool._charged == 0


def test_decoder_segments_share_live_budget():
    pool = graph.DenseGraphPool()
    pool.branch_backward = True
    pool.byte_budget = 2 * graph.GRAPH_BUDGET
    shape = (1, 8701, 2816)
    assert not graph.DenseGraphPool.supports_shape(shape)
    assert pool.for_shape(shape) is pool
    x = torch.empty(1, device="meta")
    with (
        patch("torch.cuda.current_stream"),
        patch("torch.cuda.memory_reserved", return_value=0),
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch.object(graph, "memory_snapshot", return_value=MagicMock(ceiling=60 * 2**30)),
        patch.object(graph, "_DenseGraph") as slot,
    ):
        for _ in range(30):
            for op in (torch.neg, torch.sin, torch.cos):
                pool.run(op, x)
        assert slot.call_count == pool.captures == 3
        assert pool.replays == 90


def test_replay_refreshes_weights_and_copies_outputs():
    graph_handle = MagicMock()
    x, weight = torch.randn(8, 3), torch.randn(5, 3)
    with (
        patch("torch.cuda.CUDAGraph", return_value=graph_handle),
        patch("torch.cuda.current_stream"),
        patch("torch.cuda.Stream"),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch("torch.Tensor.record_stream"),
        patch("torch.cuda.synchronize") as sync,
    ):
        slot = graph._DenseGraph(dense._bf16_forward, (x, weight))
        graph_handle.capture_begin.assert_called_once_with(capture_error_mode="thread_local")
        graph_handle.capture_end.assert_called_once_with()
        sync.assert_not_called()

    graph_handle.replay.side_effect = lambda: torch.mm(slot.inputs[0], slot.inputs[1].T, out=slot.outputs[0])
    a = slot.replay(None)[0]
    old = x @ weight.T
    weight.add_(1)
    b = slot.replay((x, weight))[0]
    assert torch.equal(a, old)
    assert torch.equal(b, x @ weight.T)


@pytest.mark.parametrize("finish", ["consume", "abandon", "disable", "teardown", "error", "oom"])
def test_backward_replay_is_joined_once(monkeypatch, finish):
    calls = []
    done = object()
    owner = SimpleNamespace(cuda_stream=1, wait_event=calls.append, wait_stream=lambda stream: calls.append("error"))
    side = SimpleNamespace(wait_stream=lambda stream: calls.append("fork"), record_event=lambda: done)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: owner)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = torch.arange(5.0)
    pool = graph.DenseGraphPool()
    pool.for_shape((1, 5))
    assert pool.start_backward(torch.neg, side, x) is None
    slot = object.__new__(graph._DenseGraph)
    slot.owner = owner
    slot.pending = None
    slot.inputs, slot.outputs = (x.clone(),), (x.clone(),)

    def launch():
        calls.append("launch")
        if finish == "oom":
            raise torch.OutOfMemoryError()
        if finish == "error":
            raise RuntimeError("replay failed")
        slot.outputs[0].copy_(-slot.inputs[0])

    slot.graph = SimpleNamespace(replay=launch)
    pool._slots[pool._key(torch.neg, (x,))] = slot
    if finish == "oom":
        assert pool.start_backward(torch.neg, side, x) is None and pool._disabled
        assert calls == ["fork", "launch", "error"]
        return
    if finish == "error":
        with pytest.raises(RuntimeError, match="replay failed"):
            pool.start_backward(torch.neg, side, x)
        assert calls == ["fork", "launch", "error"]
        return
    event = pool.start_backward(torch.neg, side, x)
    assert event is done and pool.start_backward(torch.neg, side, x) is None
    assert calls == ["fork", "launch"]
    if finish == "teardown":
        pool.drain()
        pool.drain()
        assert slot.pending is None and not pool._disabled
    elif finish == "disable":
        pool.for_shape((2, 5))
        assert not pool._slots
    else:
        seed = x if finish == "consume" else x + 1
        (y,) = pool.run(torch.neg, seed, event=event if finish == "consume" else None)
        assert torch.equal(y, -seed) and y.data_ptr() != slot.outputs[0].data_ptr()
    assert calls == ["fork", "launch", done] + (["launch"] if finish == "abandon" else [])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_packed_mlp_gradients_match_separate_projections(monkeypatch, dtype):
    # Emulate just the Triton pointwise kernels. Check both dense backward branches and dW.
    def glu_backward(gate, up, da, dg, du, combine, *, act):
        with torch.enable_grad():
            g, u = gate.detach().requires_grad_(), up.detach().requires_grad_()
            value = combine(g, u)
            grad_g, grad_u = torch.autograd.grad(value, (g, u), da)
        dg.copy_(grad_g)
        du.copy_(grad_u)
        act.copy_(value)

    monkeypatch.setattr(dense, "_glu_forward", lambda g, u, fn: fn(g, u))
    monkeypatch.setattr(dense, "_glu_backward", glu_backward)
    x, gate, up, down = inputs = tuple(
        torch.randn(shape, dtype=dtype, requires_grad=True) for shape in ((1, 9, 16), (8, 16), (8, 16), (16, 8))
    )
    act = GluCombine.gelu_tanh()(x @ gate.T, x @ up.T)
    expected = act @ down.T
    result = dense._SharedGeGLU.apply(*inputs, graph.DenseGraphPool())
    assert torch.equal(result, expected)
    dy = torch.randn_like(result)
    want = torch.autograd.grad(expected, inputs, dy)
    got = torch.autograd.grad(result, inputs, dy)
    assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self._halo_glu_mul = GluCombine.gelu_tanh()
        self.gate_proj = nn.Linear(16, 8, bias=False)
        self.up_proj = nn.Linear(16, 8, bias=False)
        self.down_proj = nn.Linear(8, 16, bias=False)

    def forward(self, x):
        return self.down_proj(self._halo_glu_mul(self.gate_proj(x), self.up_proj(x)))


def test_install_honors_graph_flag_and_hooks(monkeypatch):
    block = _MLP()
    layers = [SimpleNamespace(mlp=block)]
    x = torch.randn(1, 7, 16)
    expected = block(x)
    monkeypatch.delenv("HALO_OPT_GEMMA4_DENSE_FP8", raising=False)
    monkeypatch.setenv("HALO_OPT_GEMMA4_GRAPH", "0")
    assert dense.install_gemma_dense(layers) == 0
    monkeypatch.delenv("HALO_OPT_GEMMA4_GRAPH")
    assert dense.install_gemma_dense(layers, graphs_enabled=False) == 0
    with block.gate_proj.register_forward_hook(lambda m, args, y: y):
        assert dense.install_gemma_dense(layers) == 0
    assert dense.install_gemma_dense(layers) == 1
    assert dense.install_gemma_dense(layers) == 0
    assert torch.equal(block(x), expected)
    with block.gate_proj.register_forward_hook(lambda m, args, y: torch.zeros_like(y)):
        assert not block(x).count_nonzero()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
