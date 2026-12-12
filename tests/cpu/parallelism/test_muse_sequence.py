"""TP2 sequence checkpoints and ordered column-gradient collectives against replicated BF16 oracles."""

import weakref
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

from halo.distributed.tensor_parallel.local_linears import shard_linear
from halo.distributed.tensor_parallel.muse_glimmer import decoder, projections, replay, sequence_parallel


def _same(a, b):
    if hasattr(a, "to_local"):
        a, b = a.to_local(), b.to_local()
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def _columns(rank, tokens, hidden=16):
    torch.manual_seed(125)
    x = torch.randn(1, tokens, hidden, dtype=torch.bfloat16, requires_grad=True)
    torch.manual_seed(42 + rank)
    for widths in ((16, 8, 8, 16), (32, 32)):
        weights = [torch.randn(width, hidden, dtype=x.dtype, requires_grad=True) for width in widths]
        if len(widths) == 4:
            out = projections.AttentionColumns.apply(dist.group.WORLD, x, *weights)
        else:
            out = projections.PairedColumns.apply(x, *weights, dist.group.WORLD, False)
        grads = tuple(torch.randn_like(y) for y in out)
        with (
            patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as rs,
            patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as ag,
        ):
            dx, *dw = torch.autograd.grad(out, (x, *weights), grads)
        assert rs.call_count == ag.call_count == int(tokens >= 4096 and tokens * hidden % 2 == 0)
        assert all(c.kwargs["async_op"] for c in rs.call_args_list + ag.call_args_list)
        order = (3, 2, 1, 0) if len(widths) == 4 else (0, 1)
        expected = sum(grads[i] @ weights[i].detach() for i in order)
        dist.all_reduce(expected)
        _same(dx, expected)
        for grad, value in zip(grads, dw, strict=True):
            _same(value, grad[0].T @ x[0])


def _norm(x, weight=None, *, eps, weight_offset=0.0):
    return F.rms_norm(x.float(), (x.size(-1),), None if weight is None else weight.float() + weight_offset, eps).to(
        x.dtype
    )


def _down(g, u, w):
    return F.linear(F.silu(g) * u, w)


def _layer(mesh):
    cfg = muse.MuseGlimmerTextConfig(
        vocab_size=32,
        bos_token_id=0,
        eos_token_id=1,
        hidden_size=16,
        intermediate_size=64,
        head_dim=128,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        layer_rope_theta=[0.0],
    )
    cfg._attn_implementation = "flash_attention_2"
    layer = muse.MuseGlimmerTextDecoderLayer(cfg, 0).bfloat16().train()
    layer.mlp._fp8_columns = False
    for i, linear in enumerate(decoder.projections(layer)):
        shard_linear(linear, "colwise" if i < 6 else "rowwise", mesh)
    assert decoder.install_decoder(SimpleNamespace(config=cfg, layers=[layer]), mesh, _norm, 0)
    cfg._attn_implementation = "eager"
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    return layer


def _retention(layer, seed):
    torch.manual_seed(seed)
    # Small individual documents keep eager attention linear in the batch size.
    x = torch.randn(65, 64, 16, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    params = (x, *layer.parameters())
    with patch.object(decoder.GatedDown, "apply", _down):
        layer.gradient_checkpointing = False
        with patch.object(sequence_parallel, "SEQUENCE_ROWS", 10000):
            y = layer(x)
            reference = torch.autograd.grad(y, params, grad)
        layer.gradient_checkpointing = True
        for keep in (False, True):
            layer._muse_keep_attention = keep
            with (
                patch.object(decoder, "_attention", wraps=decoder._attention) as attention,
                patch.object(decoder, "_feedforward", wraps=decoder._feedforward) as mlp,
                patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
            ):
                z = layer(x)
                _same(z, y)
                assert not gather.called
                gradients = torch.autograd.grad(z, params, grad)
                assert (attention.call_count, mlp.call_count) == (1 if keep else 2, 2)
                assert gather.call_count == 3
                assert not gather.call_args_list[0].kwargs.get("async_op")
            for a, b in zip(gradients, reference, strict=True):
                _same(a, b)


def _checkpoint(tokens):
    base = torch.randn(1, tokens, 8, dtype=torch.bfloat16, requires_grad=True)
    x = base + 1
    ref = weakref.ref(x)
    with patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as ag:
        y = sequence_parallel.checkpoint_decoder(
            partial(checkpoint, use_reentrant=False), torch.square, x, dist.group.WORLD
        )
        del x
        if tokens > 4096:
            assert ref() is None
        _same(torch.autograd.grad(y.sum(), base)[0], (base + 1) * 2)
        if tokens <= 4096:
            assert not ag.called
        else:
            assert ag.call_count == 1
            shard = ag.call_args.args[1]
            assert shard.shape == ((tokens + 1) // 2, 8)
            assert shard.untyped_storage().nbytes() == shard.nbytes


def _replay_or_checkpoint(tokens, allowed):
    """Compare both replay storage modes or a real two-rank checkpoint against eager BF16."""
    graph = replay.DecoderReplay(tokens)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    kw = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu, "max_length_q": tokens, "max_length_k": tokens}
    x = torch.randn(1, tokens, 16, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(16, 16, dtype=x.dtype, requires_grad=True)
    metadata = SimpleNamespace(is_cuda=True, dtype=x.dtype, device=x.device, shape=x.shape, requires_grad=True)
    with patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
        supported = graph.supports(metadata, (weight,), (), kw)
        assert supported is allowed
        assert not graph.supports(metadata, (weight,), (), kw | {"max_length_q": tokens - 1})

    def project(value):
        return F.linear(value, weight).tanh()

    if supported:
        # Emulate the two captured launches with CPU buffers. The production autograd
        # functions must restore the first result after the second launch overwrites it.
        a, w, *markers = replay.static_inputs((x, weight, cu, cu), 2)
        state, dy, dx, dw = (torch.empty_like(t) for t in (x, x, x, weight))

        def forward():
            state.copy_(F.linear(a, w).tanh())

        def backward():
            dz = torch.ops.aten.tanh_backward(dy, state)
            dx.copy_(dz @ w)
            dw.copy_(dz[0].T @ a[0])

        inputs = (a, w, *markers)
        graph.graphs[None, 0] = SimpleNamespace(
            inputs=inputs,
            signature=tuple((t.shape, t.dtype, t.device) for t in inputs),
            output=state,
            saved=(state,),
            dy=dy,
            grads=(dx, dw),
            forward_graph=SimpleNamespace(replay=forward),
            backward_graph=SimpleNamespace(replay=backward),
        )
        with patch.object(torch.cuda, "current_stream", return_value=object()):
            first = graph.run(None, None, x, (weight,), (), kw)
            result = graph.run(None, None, first, (weight,), (), kw, recompute=True)
        assert graph.calls == 2
    else:
        run = partial(checkpoint, use_reentrant=False)
        first = sequence_parallel.checkpoint_decoder(run, project, x, dist.group.WORLD)
        result = sequence_parallel.checkpoint_decoder(run, project, first, dist.group.WORLD)
        assert not graph.graphs and graph.calls == 0
    expected = project(project(x))
    grad = torch.randn_like(x)
    for left, right in zip(
        (result, *torch.autograd.grad(result, (x, weight), grad)),
        (expected, *torch.autograd.grad(expected, (x, weight), grad)),
        strict=True,
    ):
        assert left.dtype == right.dtype == torch.bfloat16
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))


def _single_document(layer, tokens):
    # CPU scaled dot-product attention avoids a dense score matrix on the longer documents.
    x = torch.randn(1, tokens, 16, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    inputs = (x, *layer.parameters())
    with patch.object(decoder.GatedDown, "apply", _down):
        layer.gradient_checkpointing = False
        ref = layer(x)
        expected = torch.autograd.grad(ref, inputs, grad)
        layer.gradient_checkpointing = True
        out = layer(x)
        actual = torch.autograd.grad(out, inputs, grad)
    for left, right in zip((out, *actual), (ref, *expected), strict=True):
        if hasattr(left, "to_local"):
            left, right = left.to_local(), right.to_local()
        assert left.dtype == right.dtype == torch.bfloat16
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))


def _worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        for tokens in (2048, 4096, 4097, 7168, 8192, 16384, 32768):
            _columns(rank, tokens)
            torch.manual_seed(43)
            _checkpoint(tokens)
        torch.manual_seed(43)
        layer = _layer(DeviceMesh("cpu", [0, 1]))
        layer.self_attn.config._attn_implementation = "sdpa"
        for tokens, allowed in (
            (768, True),
            (1024, True),
            (1536, True),
            (2048, True),
            (3072, True),
            (4096, True),
            (5120, True),
            (6144, True),
        ):
            _columns(rank, tokens)
            torch.manual_seed(43)
            _replay_or_checkpoint(tokens, allowed)
            _single_document(layer, tokens)
        _columns(rank, 4097, hidden=15)
        layer.self_attn.config._attn_implementation = "eager"
        for seed in (42, 125, 2026, 111, 777):
            _retention(layer, seed)
    finally:
        dist.destroy_process_group()


def test_sequence_two_ranks(tmp_path):
    torch.multiprocessing.start_processes(_worker, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


@pytest.mark.parametrize("columns", [2, 4])
def test_backward_overlap_order(monkeypatch, columns):
    events = []

    def launch(op, dst, src, *, group, async_op):
        assert async_op
        events.append(op)
        return SimpleNamespace(wait=lambda: events.append(op + " done"))

    monkeypatch.setattr(dist, "reduce_scatter_tensor", partial(launch, "scatter"))
    monkeypatch.setattr(dist, "all_gather_into_tensor", partial(launch, "gather"))

    class WeightGradient:
        def flatten(self, *args):
            events.append("dw")
            return torch.ones(4096, 2)

    x = torch.ones(1, 4096, 8)
    sequence_parallel.column_weight_gradients(x, x.clone(), [WeightGradient()] * columns, None)
    assert events == ["scatter", "dw", "scatter done", "gather"] + ["dw"] * (columns - 1) + ["gather done"]


def test_replay_budget_allows_replicated_graph_inputs(monkeypatch):
    for limit in (977, 3571):
        monkeypatch.setattr(sequence_parallel, "SEQUENCE_ROWS", limit)
        for tokens in range(1, 2 * limit + 1):
            assert sequence_parallel.supports_replay_workload(1, tokens)
            assert sequence_parallel.supports_replay_workload(2, tokens)
        for batch, length in ((None, 1), (0, 1), (1, None), (1, -1), (1, 0), (1, True), (1, 2.5)):
            assert not sequence_parallel.supports_replay_workload(batch, length)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
