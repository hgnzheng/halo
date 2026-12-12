"""Check decoder gradients, replay storage and the adaptive memory bound."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

from halo.callbacks.muse_memory import MuseMemoryCallback
from halo.distributed.tensor_parallel.local_linears import shard_linear
from halo.distributed.tensor_parallel.muse_glimmer import decoder, replay
from halo.distributed.tensor_parallel.muse_glimmer.checkpoint_budget import (
    ReplayBudget,
    activation_bytes,
    adapt,
    peak_limit,
    shape_budget,
)
from halo.hardware import DeviceCapabilities, physical_budget

GIB = 1 << 30


def _norm(x, weight=None, *, eps, weight_offset=0.0):
    z = x.float()
    z = z * (z.square().mean(-1, keepdim=True) + eps).rsqrt()
    if weight is not None:
        z = z * (weight.float() + weight_offset)
    return z.to(x.dtype)


def _down(g, u, w):
    return F.linear(F.silu(g) * u, w)


def _check_layer(mesh, local):
    cfg = muse.MuseGlimmerTextConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        layer_types=["sliding_attention" if local else "full_attention"],
        layer_rope_theta=[500000.0 if local else 0.0],
    )
    cfg._attn_implementation = "eager"
    layer = muse.MuseGlimmerTextDecoderLayer(cfg, 0)
    layer.mlp._fp8_columns = False
    layer.train()
    for i, proj in enumerate(decoder.projections(layer)):
        shard_linear(proj, "colwise" if i < 6 else "rowwise", mesh)
    assert decoder.supports_decoder(layer, mesh)
    x = torch.randn(2, 7, 64, requires_grad=True)
    pos = torch.randn(2, 7, 128)
    rotary = (pos.cos(), pos.sin()) if local else ()
    mask = torch.ones(1, 1, 7, 7).triu(1) * -1e4
    params = (x, *layer.parameters())
    seed = torch.randn_like(x)
    ref = layer(x, position_embeddings=rotary or None, attention_mask=mask)
    ref_grads = torch.autograd.grad(ref, params, seed)
    with (
        patch.object(decoder.GatedDown, "apply", _down),
        patch.object(dist, "all_reduce", wraps=dist.all_reduce) as ar,
    ):
        out = decoder.decoder(
            layer, mesh.get_group(), _norm, mask, {}, x, tuple(decoder.decoder_weights(layer)), rotary
        )
        grads = torch.autograd.grad(out, params, seed)
        assert ar.call_count == 4
        assert sum(c.kwargs.get("async_op", False) for c in ar.call_args_list) == 2
    torch.testing.assert_close(out, ref)
    for grad, expected in zip(grads, ref_grads, strict=True):
        if hasattr(grad, "to_local"):
            grad, expected = grad.to_local(), expected.to_local()
        torch.testing.assert_close(grad, expected, rtol=2e-4, atol=5e-5)
    layer.self_attn.attention_dropout = 0.1
    assert not decoder.supports_decoder(layer, mesh)


def _rank(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        torch.manual_seed(123)
        mesh = DeviceMesh("cpu", [0, 1])
        for local in (True, False):
            _check_layer(mesh, local)
    finally:
        dist.destroy_process_group()


def test_decoder_gradients(tmp_path):
    torch.multiprocessing.start_processes(_rank, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


@pytest.mark.parametrize("batch,length", [(1, 1024), (1, 2048), (1, 4096), (7, 1024), (3, 2048)])
@pytest.mark.parametrize("graph", [False, True])
def test_layer_budget(batch, length, graph):
    cfg = SimpleNamespace(
        hidden_size=6656,
        intermediate_size=19968,
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=2,
        vocab_size=202048,
        _attn_implementation="flash_attention_2",
    )
    tokens = batch * length
    cost, _ = activation_bytes(cfg, batch, length, True)
    assert cost < activation_bytes(cfg, batch, length)[0]
    price, extra = shape_budget(cfg, batch, length, (batch, length, 2), 52, cost, compact=True, graph=graph)
    assert price >= cost
    limit = physical_budget(80 * GIB, 80 * GIB)
    keep = ReplayBudget(limit - 55 * GIB, extra, price, 1).count(52)
    assert 55 * GIB + keep * price + extra <= limit
    if not graph and tokens <= 2048:
        assert keep >= 47
    if keep < 52:
        assert 55 * GIB + (keep + 1) * price + extra > limit
    short = shape_budget(cfg, batch, length, (batch, length // 2, 2), 52, cost // 2, compact=True, graph=graph)
    assert short[0] == price and short[1] > extra
    large = shape_budget(cfg, batch, length, (batch, length, 2), 52, cost * 2, compact=True, graph=graph)
    assert large[0] > price
    assert ReplayBudget(physical_budget(59 * GIB, 80 * GIB) - 55 * GIB, extra, price, 1).count(52) == 0


def test_two_outstanding_graph_results():
    # A CPU stand-in for a captured product with a nonlinear intermediate.
    x, w, state, y, dy, dx, dw = torch.empty(7, 5).unbind()

    def forward():
        torch.mul(x, w, out=state)
        torch.square(state, out=y)

    def backward():
        dx.copy_(2 * dy * state * w)
        dw.copy_(2 * dy * state * x)

    graph = SimpleNamespace(
        inputs=(x, w),
        saved=(state,),
        output=y,
        dy=dy,
        grads=(dx, dw),
        forward_graph=SimpleNamespace(replay=forward),
        backward_graph=SimpleNamespace(replay=backward),
    )
    inputs = [torch.randn(5, requires_grad=True) for _ in range(4)]
    first = replay._Layer.apply(graph, *inputs[:2])
    second = replay._Layer.apply(graph, *inputs[2:])
    expected = (inputs[0] * inputs[1]).square() + (inputs[2] * inputs[3]).square()
    torch.testing.assert_close(first + second, expected)
    torch.testing.assert_close(
        torch.autograd.grad((first + second).sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
    )


def test_replay_admission(monkeypatch):
    shape = (1, 1024)
    x = SimpleNamespace(is_cuda=True, shape=shape + (6656,), requires_grad=True, dtype=torch.bfloat16, device="cpu")
    w = SimpleNamespace(requires_grad=True, dtype=x.dtype)
    pos = SimpleNamespace(requires_grad=False, shape=shape + (128,), dtype=x.dtype)
    cu = torch.tensor([0, 1024], dtype=torch.int32)
    x.device = cu.device
    kw = {"max_length_q": 1024, "max_length_k": 1024, "cu_seq_lens_q": cu, "cu_seq_lens_k": cu}
    graph = replay.DecoderReplay(1024)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert graph.supports(x, (w,), (pos, pos), kw)
    assert graph.supports(x, (w,), (), kw)
    assert not graph.supports(x, (w,), (), {})
    assert graph.supports(x, (w,), (), {}, auto_positions=True)
    graph.varlen = False
    assert not graph.supports(x, (w,), (), kw)
    graph.varlen = True
    assert not graph.supports(x, (w,), (), {}, auto_positions=True)
    for extra in (
        {"max_length_k": 256},
        {"cu_seq_lens_q": torch.tensor([0, 512, 1024], dtype=torch.int32)},
        {"use_cache": True},
        {"unknown": True},
    ):
        assert not graph.supports(x, (w,), (), kw | extra)
    w.requires_grad = False
    assert not graph.supports(x, (w,), (), kw)


def test_memory_agreement(monkeypatch):
    cfg = SimpleNamespace(
        hidden_size=6656,
        intermediate_size=19968,
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=2,
        vocab_size=202048,
        _attn_implementation="flash_attention_2",
    )
    layers = [SimpleNamespace(gradient_checkpointing=True) for _ in range(52)]
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers)),
        config=SimpleNamespace(text_config=cfg),
        parameters=lambda: iter([torch.tensor(0)]),
        _muse_decoder=True,
        _muse_graph_length=0,
    )
    args = SimpleNamespace(max_length=2048, per_device_train_batch_size=1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (15 * GIB, 80 * GIB))
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda device: {
            "reserved_bytes.all.current": 64 * GIB,
            "allocated_bytes.all.peak": 55 * GIB,
            "inactive_split_bytes.all.current": 0,
        },
    )

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 55 * GIB)
    monkeypatch.setattr(
        "halo.distributed.tensor_parallel.muse_glimmer.checkpoint_budget.peak_limit", lambda d: 71 * GIB
    )
    monkeypatch.setattr("halo.callbacks.muse_memory.peak_limit", lambda d: 70 * GIB)

    def minimum(v, op):
        assert op == dist.ReduceOp.MIN
        _, workspace = shape_budget(cfg, 1, 2048, observed, 52, GIB // 4, compact=True)
        v[2] = -((16 * GIB - workspace) // 38 + 1)

    monkeypatch.setattr(dist, "all_reduce", minimum)
    observed = (1, 2048, 2)
    assert adapt(model, args, None, observed)[0] == []
    kept, price = adapt(model, args, SimpleNamespace(layer_recompute_bytes=GIB // 4), observed)
    assert len(kept) == 37 and [layer.gradient_checkpointing for layer in layers] == [True] * 15 + [False] * 37
    cb = MuseMemoryCallback()
    cb.steps, cb.retained, cb.price = 3, kept, price
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 70 * GIB + 1)

    def maximum(v, op):
        assert op == dist.ReduceOp.MAX and v.item() == 1
        v.fill_(3)

    monkeypatch.setattr(dist, "all_reduce", maximum)
    cb.on_step_end(args, None, None, model)
    assert [layer.gradient_checkpointing for layer in layers] == [True] * 18 + [False] * 34
    # Later peaks cannot trip a fixed SKU assertion after calibration.
    cb.steps += 3
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: pytest.fail("steady state probe"))
    cb.on_step_end(args, None, None, model)


@pytest.mark.parametrize(
    "free,total,fraction", [(20, 80, 1.0), (20, 80, 0.8), (40, 96, 0.95), (80, 141, 1.0), (180, 288, 1.0)]
)
def test_allocator_limit(monkeypatch, free, total, fraction):
    monkeypatch.setattr(DeviceCapabilities, "probe", lambda d: DeviceCapabilities(9, 0, 132, total * GIB, free * GIB))
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda d: fraction)
    monkeypatch.setattr(
        torch.cuda,
        "memory_stats",
        lambda d: {"reserved_bytes.all.current": 56 * GIB, "inactive_split_bytes.all.current": GIB},
    )
    assert peak_limit("cuda") == min(
        int(total * GIB * fraction) - GIB, physical_budget((free + 55) * GIB, total * GIB)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
