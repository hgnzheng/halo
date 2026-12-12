"""TP2 row and column gradients, paired graph replay, memory limits and FP8 operand layout."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.callbacks.muse_memory import MuseMemoryCallback
from halo.distributed import fsdp, grad_reduce
from halo.distributed.tensor_parallel.muse_glimmer import checkpoint_budget as budget
from halo.distributed.tensor_parallel.muse_glimmer import pointwise, projections, replay
from halo.distributed.tensor_parallel.muse_glimmer.row_parallel import RowLinear, row_sum
from halo.trainers.loop.step_guard import NonFiniteStepGuardMixin
from halo.trainers.parallelism.grad_clipping import local_bucket_norms, local_grad_norm_sq


def _exact(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0)


def _row_case(group, length):
    x = torch.randn(1, length, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(16, 32, dtype=x.dtype, requires_grad=True)
    ref = F.linear(x, w)
    expected = ref.detach().clone()
    dist.all_reduce(expected, group=group)
    grad = torch.randn_like(ref)
    with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as ar:
        result = RowLinear.apply(x, w, group)
        assert ar.call_count == (2 if length >= 2048 and length % 2 == 0 else 1)
        assert all(c.kwargs["async_op"] for c in ar.call_args_list)
    _exact(result, expected)
    _exact(torch.autograd.grad(result, (x, w), grad), torch.autograd.grad(ref, (x, w), grad))
    with (
        torch.no_grad(),
        patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as rs,
        patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as ag,
    ):
        result = row_sum(x, len(w), projections.down_projector(x, w, False), group, scatter=True)
        assert rs.call_count == ag.call_count == (2 if length in (2048, 4096) else 0)
        assert all(c.kwargs["async_op"] for c in rs.call_args_list + ag.call_args_list)
    _exact(result, expected)


def _packed_case(group):
    x = torch.randn(1, 32, 64, dtype=torch.bfloat16, requires_grad=True)
    weights = [torch.randn(n, 64, dtype=x.dtype) for n in (32, 16, 16, 32, 48, 48)]
    values = (x, *weights)
    inputs = replay.static_inputs(values, len(values))
    assert len({w.untyped_storage().data_ptr() for w in inputs[1:]}) == 1
    for w in weights:
        w.requires_grad_()

    def columns(x, q, k, v, gate, g, u):
        return (
            *projections.AttentionColumns.apply(group, x, q, k, v, gate),
            *projections.PairedColumns.apply(x, g, u, group, False),
        )

    expected = columns(*values)
    with patch.object(F, "linear", wraps=F.linear) as linear, patch.object(torch, "bmm", wraps=torch.bmm) as bmm:
        actual = columns(*inputs)
        assert (linear.call_count, bmm.call_count) == (1, 1)
    _exact(actual, expected)
    delta = tuple(torch.randn_like(o) for o in actual)
    _exact(torch.autograd.grad(actual, inputs, delta), torch.autograd.grad(expected, values, delta))


def _rank(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        for seed in (42, 125, 2026):
            torch.manual_seed(seed + rank)
            for length in (1024, 2048, 2049, 4096, 8192, 16384):
                _row_case(dist.group.WORLD, length)
            _packed_case(dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def test_two_rank_projections(tmp_path):
    torch.multiprocessing.start_processes(_rank, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


@pytest.mark.parametrize("short", [True, False])
def test_prefetch_each_unit_once(short):
    calls = []

    def module(index):
        def schedule(targets):
            calls.append((index, [t.index for t in targets]))

        return SimpleNamespace(index=index, set_modules_to_forward_prefetch=schedule)

    layers = [module(i) for i in range(10)]
    units = [[i, i + 1] for i in range(0, len(layers), 2)]
    model = SimpleNamespace(_muse_prefetch_two=short, _muse_graph_length=17 if short else 0)
    fsdp._configure_muse_prefetch(model, module(-1), layers, units, [[] for _ in layers])
    if short:
        assert calls == [(-1, [0]), (0, [2, 4]), (2, [6]), (4, [8])]
        assert [layer._muse_segment for layer in layers] == [i // 2 for i in range(len(layers))]
    else:
        assert calls == [(0, [2]), (2, [4]), (4, [6]), (6, [8])]
        assert not any(hasattr(layer, "_muse_segment") for layer in layers)


def test_gradient_bucket_preserves_views(monkeypatch):
    values = [torch.randn(7, 9, dtype=torch.bfloat16).T, torch.randn(3, dtype=torch.bfloat16)]
    before = [g.clone() for g in values]
    pointers = [g.data_ptr() for g in values]

    def reduce(tensor, **kwargs):
        assert kwargs["async_op"]
        return SimpleNamespace(wait=lambda: tensor.mul_(3))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    with patch.object(torch, "_foreach_copy_", wraps=torch._foreach_copy_) as copy:
        grad_reduce.reduce_grads_bucketed(values, fp32=True, divisor=2)
        assert copy.call_count == 1
    assert pointers == [g.data_ptr() for g in values]
    for value, saved in zip(values, before, strict=True):
        _exact(value, (saved.float() * 3 / 2).bfloat16())


def test_first_sum_starts_before_second_product(monkeypatch):
    order = []
    x = torch.arange(4096).view(1, 2048, 2).float()

    def project(src, dst):
        order.append("mm")
        dst.copy_(src)

    def reduce(dst, group, async_op):
        assert async_op
        order.append("start")

        def wait():
            order.append("wait")
            dst.mul_(2)

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    _exact(row_sum(x, 2, project, None), x * 2)
    assert order == ["mm", "start", "mm", "start", "wait", "wait"]


@pytest.mark.parametrize("second_rotary", [False, True])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_segment_layout(monkeypatch, second_rotary, checkpoint):
    r = replay.DecoderReplay(2048)
    x, w, u = [torch.randn(8, requires_grad=True) for _ in range(3)]
    pos = (torch.randn(8), torch.randn(8))
    tail = pos if second_rotary else ()
    layer = SimpleNamespace(
        _muse_segment=1, gradient_checkpointing=checkpoint, self_attn=SimpleNamespace(sliding_window=2048)
    )

    def apply(markers, value, tensors, rotation):
        return value * tensors[0] + sum(rotation)

    def run(key, fn, hidden, params, positions, kw, *, recompute, layers):
        assert layers == 2 and recompute == checkpoint
        assert key == (2048, 2, 2048 if second_rotary else None, len(tail))
        return fn(kw, hidden, params, positions)

    monkeypatch.setattr(r, "run", run)
    with r.segments():
        carry = r.pair(layer, apply, x, (w,), pos, {})
        if not second_rotary:
            layer.self_attn.sliding_window = None
        y = r.pair(layer, apply, carry, (u,), tail, {})
    ref = (x * w + sum(pos)) * u + sum(tail)
    _exact(y, ref)
    _exact(torch.autograd.grad(y.sum(), (x, w, u)), torch.autograd.grad(ref.sum(), (x, w, u)))
    with pytest.raises(RuntimeError, match="Incomplete"), r.segments():
        r.pair(layer, apply, x, (w,), pos, {})
    assert r.pending is None and not r.in_decoder
    with pytest.raises(RuntimeError, match="FSDP unit"), r.segments():
        r.pair(layer, apply, x, (w,), pos, {})
        layer._muse_segment = 2
        r.pair(layer, apply, x, (u,), tail, {})


def test_replay_stages_positions_once_per_layout():
    r = replay.DecoderReplay(17)
    x, w, pos = torch.randn(3, 17, dtype=torch.bfloat16).unbind()
    offsets = torch.tensor([0, 17], dtype=torch.int32)
    inputs = (x, w, pos, offsets)
    graph = SimpleNamespace(inputs=tuple(torch.empty_like(t) for t in inputs), grads=(x, w))
    r.graphs[None] = graph
    with patch.object(torch, "_foreach_copy_", wraps=torch._foreach_copy_) as copy:
        with r.segments():
            replay._stage(graph, inputs)
            replay._stage(graph, (w, x, pos, offsets))
            assert copy.call_count == 3
            _exact(graph.inputs[0], w)
            _exact(graph.inputs[1], x)
            pos.add_(1)
            replay._stage(graph, inputs)
            assert copy.call_count == 5
            _exact(graph.inputs[2], pos)
            other = offsets.clone()
            replay._stage(graph, (x, w, pos, other))
            assert copy.call_count == 7
        with r.segments():
            replay._stage(graph, (x, w, pos, other))
            assert copy.call_count == 9


def test_gradient_cast_layout_and_scale(monkeypatch):
    # Emulate the DeepGEMM interface with an exact CPU product to isolate
    # operand order, transpose strides and the separate gradient amax floor.
    grad = torch.randn(1, 128, 256, dtype=torch.bfloat16) * 1e-8
    w = torch.randn(256, 128, dtype=grad.dtype)
    seen = []

    def rows(x, idx, width, amax_floor):
        assert width == 256 and torch.equal(idx, torch.arange(128))
        seen.append(amax_floor)
        return x

    def blocks(t):
        assert t.data_ptr() == w.data_ptr() and t[0].stride() == w.T.stride()
        return t, torch.zeros(1)

    def product(lhs, rhs, out, gradient):
        assert gradient
        out.copy_(lhs @ rhs[0].T)

    monkeypatch.setattr(projections, "_eligible", lambda *args: True)
    monkeypatch.setattr(projections, "cast_rows_to_fp8", rows)
    monkeypatch.setattr(projections, "cast_weight_blocks_to_fp8", blocks)
    monkeypatch.setattr(projections, "_product", product)
    _exact(projections.input_gradient(grad, w, True), grad @ w)
    _exact(projections.input_gradient(grad, w, False), grad @ w)
    assert seen == [0.0]


def test_graph_released_memory(monkeypatch):
    layers = [SimpleNamespace(gradient_checkpointing=i < 48) for i in range(52)]
    graph = SimpleNamespace(graphs={0: object()}, stream=object())
    text = SimpleNamespace(layers=layers, _muse_replay=graph)
    model = SimpleNamespace(model=SimpleNamespace(language_model=text), _muse_selective=False)
    cb = MuseMemoryCallback()
    cb.eager_count = 16
    cb._restore_eager(model)
    assert not graph.graphs and graph.stream is None
    assert len(cb.active) == 16 and sum(l.gradient_checkpointing for l in layers) == 36


@pytest.mark.parametrize("mixed", [True, False])
def test_norm_buckets(mixed):
    buckets = {
        "tp": [torch.randn(32, dtype=torch.bfloat16)],
        "empty": [],
        "other": [],
        "dp": [torch.randn(16, dtype=torch.float32 if mixed else torch.bfloat16)],
    }
    expected = {k: local_grad_norm_sq(v, device="cpu") for k, v in buckets.items()}
    with patch.object(torch, "_foreach_norm", wraps=torch._foreach_norm) as norm:
        actual = local_bucket_norms(buckets, "cpu")
        assert norm.call_count == 1 + int(mixed)
    _exact(actual, expected)
    assert actual["empty"].data_ptr() != actual["other"].data_ptr()


def test_fused_adamw_skip_belongs_to_muse():
    guard = NonFiniteStepGuardMixin()
    guard.model = SimpleNamespace(_halo_muse_text_sft=True)
    guard.state = SimpleNamespace(logging_steps=1, global_step=0)
    guard.args = SimpleNamespace(logging_strategy="steps")
    guard._tr_loss = torch.tensor(0.5)
    guard._tr_loss_before_step = torch.tensor(0.0)
    p = torch.nn.Parameter(torch.ones(4))
    p.grad = torch.full_like(p, float("inf"))
    guard.optimizer = torch.optim.AdamW([p], fused=True)
    guard._get_grad_norm(guard.model, torch.tensor(float("inf")))
    assert guard._device_skip is not None
    assert not guard._hand_over_verdict(guard.optimizer)
    assert guard._adamw_found_inf.item() == 1 and guard._tr_loss.item() == 0
    assert guard._unread_verdict[0] == 1


@pytest.mark.parametrize("ready", [False, True])
def test_verdict_ready(ready):
    calls = []
    guard = NonFiniteStepGuardMixin()
    guard.model = SimpleNamespace(_halo_muse_text_sft=True)
    guard._verdict_copied = SimpleNamespace(query=lambda: ready, synchronize=lambda: calls.append("wait"))
    guard._verdict_norm = torch.tensor(2.0)
    optimizer = SimpleNamespace(settle_step=lambda skipped: calls.append(skipped))
    guard._unread_verdict = 1, optimizer
    guard._settle_device_verdict()
    assert calls == ([False] if ready else ["wait", False])


@pytest.mark.parametrize("full", [False, True])
def test_mlp_precision_dispatch(monkeypatch, full):
    # An exact backend isolates where FP8 conversion is requested. Check the
    # weight gradients independently, including the down product rebuilt in backward.
    directions = []

    def project(x, *weights, gradient=False):
        directions.extend([gradient] * len(weights))
        return tuple(F.linear(x, w) for w in weights)

    def gradient(g, u, dy, product):
        product.copy_(F.silu(g) * u)
        return torch.ops.aten.silu_backward(dy * u, g), dy * F.silu(g)

    monkeypatch.setattr(projections, "fp8_forward", project)
    monkeypatch.setattr(pointwise, "fp8_forward", project)
    monkeypatch.setattr(pointwise, "gated_product", lambda g, u: F.silu(g) * u)
    monkeypatch.setattr(pointwise, "gated_gradient", gradient)
    monkeypatch.setattr(dist, "all_reduce", lambda *a, **kw: SimpleNamespace(wait=lambda: None))
    x, gate, up, down = [
        torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True) for shape in ((16, 8), (32, 8), (32, 8), (8, 32))
    ]
    g, u = projections.PairedColumns.apply(x, gate, up, None, True, full)
    y = pointwise.GatedDown.apply(g, u, down, full)
    ref = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
    _exact(y, ref)
    seed = torch.randn_like(y)
    parameters = x, gate, up, down
    _exact(torch.autograd.grad(y, parameters, seed), torch.autograd.grad(ref, parameters, seed))
    assert directions == ([False] * 3 + [True] * 3 if full else [False] * 2)


def test_segment_budget(monkeypatch):
    gib = 1 << 30
    layers = [SimpleNamespace(gradient_checkpointing=True, _muse_segment=i // 2) for i in range(52)]
    cfg = SimpleNamespace(
        hidden_size=6656,
        intermediate_size=19968,
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=2,
        vocab_size=202048,
        _attn_implementation="flash_attention_2",
    )
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        parameters=lambda: iter([torch.tensor(0)]),
        config=SimpleNamespace(text_config=cfg),
        _muse_graph_length=4096,
        _muse_decoder=True,
        _muse_supervised=2048,
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (20 * gib, 80 * gib))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda d: {
            "allocated_bytes.all.peak": 55 * gib,
            "reserved_bytes.all.current": 60 * gib,
            "inactive_split_bytes.all.current": 0,
        },
    )

    monkeypatch.setattr(budget, "peak_limit", lambda d: 71 * gib)
    monkeypatch.setattr("halo.callbacks.muse_memory.peak_limit", lambda d: 70 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 55 * gib)
    monkeypatch.setattr(dist, "all_reduce", lambda values, op: None)
    args = SimpleNamespace(max_length=4096, per_device_train_batch_size=1)
    kept, price = budget.adapt(model, args, SimpleNamespace(layer_recompute_bytes=4096 * 141204), (1, 4096, 2))
    trial = model._muse_trial
    graph_keep = trial.count(len(layers))
    assert 0 < graph_keep < len(kept) and graph_keep % 2 == 0
    assert len(kept) == min(len(layers), trial.budget // price)
    active = budget.apply_retention(layers, graph_keep, capture=True)
    cb = MuseMemoryCallback()
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *args: 70 * gib + 1)
    cb.active = cb._recheck(model, active, trial.price, trial.segment)
    assert len(cb.active) == graph_keep - 2
    assert all(
        a.gradient_checkpointing == b.gradient_checkpointing for a, b in zip(layers[::2], layers[1::2], strict=True)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
