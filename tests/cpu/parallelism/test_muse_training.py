"""Two-rank BF16 oracles for the decoder checkpoint and pipelined vocabulary loss."""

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

from halo.callbacks.muse_memory import MuseMemoryCallback
from halo.distributed.tensor_parallel.local_linears import shard_linear
from halo.distributed.tensor_parallel.muse_glimmer import decoder, loss, projections, replay, sft
from halo.distributed.tensor_parallel.muse_glimmer.checkpoint_budget import ReplayBudget, adapt
from halo.distributed.tensor_parallel.muse_glimmer.replay import DecoderReplay
from halo.hardware import DeviceCapabilities
from halo.kernels.cuda_nvrtc import runtime
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin

GIB = 1 << 30


def _same(actual, expected):
    if hasattr(actual, "to_local"):
        actual, expected = actual.to_local(), expected.to_local()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _entropy(logits):
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


def _cpu_ce(x, targets, _target_logit, losses, _lse, grad, _weights, ignore_index):
    # Emulate Quack's out-parameter interface with an independent FP32 loss.
    with torch.enable_grad():
        logits = x.detach().float().requires_grad_()
        rows = F.cross_entropy(logits, targets, reduction="none", ignore_index=ignore_index)
        (dx,) = torch.autograd.grad(rows.sum(), logits)
    losses.copy_(rows.detach())
    grad.copy_(dx)


def _loss_case(mesh, rank, n, tile):
    rows = n + n % 2 or 2
    x = torch.randn(rows, 32, dtype=torch.bfloat16, requires_grad=True)
    full = torch.randn(64, 32, dtype=x.dtype)
    w = full.chunk(2)[rank].contiguous().requires_grad_()
    labels = torch.randint(0, len(full), (rows,))
    labels[n:] = -100
    group = mesh.get_group()
    scale, cap = 0.19611613513818404, 20.0
    with patch("quack.linear_cross_entropy.cross_entropy_fwd_out", _cpu_ce):
        value, correct, entropy = loss._TiledLinearLoss.apply(
            x, w, labels, rank, group, scale, cap, _entropy, tile, False
        )
    # Each rank scores the corresponding half of every tile. The dense
    # reference computes all rows to test the inverse permutation too.
    raw = F.linear(x, full).detach().requires_grad_()
    logits = (raw * scale / cap).tanh() * cap
    losses = F.cross_entropy(logits.float(), labels, reduction="none")
    valid = labels.ne(-100)
    metrics = [losses, (logits.argmax(-1) == labels) & valid, (_entropy(logits) * valid).float()]
    for result, metric in zip((value, correct, entropy), metrics, strict=True):
        _same(result, sum(part.chunk(2)[rank].sum() for part in metric.split(tile)))
    (dlogits,) = torch.autograd.grad(losses.sum(), raw)
    backward_seed = torch.tensor(1 / 13)
    local = (dlogits.chunk(2, dim=-1)[rank] * backward_seed).contiguous()
    expected_dx = local @ w
    dist.all_reduce(expected_dx, group=group)
    dx, dw = torch.autograd.grad(value, (x, w), backward_seed)
    _same(dx, expected_dx)
    _same(dw, local.T @ x)


def _norm(x, weight=None, *, eps, weight_offset=0.0):
    z = x.float()
    z = z * (z.square().mean(-1, keepdim=True) + eps).rsqrt()
    if weight is not None:
        z = z * (weight.float() + weight_offset)
    return z.to(x.dtype)


def _decoder_case(mesh, sliding):
    cfg = muse.MuseGlimmerTextConfig(
        vocab_size=32,
        hidden_size=64,
        intermediate_size=96,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=1,
        layer_types=["sliding_attention" if sliding else "full_attention"],
        layer_rope_theta=[500000.0 if sliding else 0.0],
    )
    cfg._attn_implementation = "flash_attention_2"
    layer = muse.MuseGlimmerTextDecoderLayer(cfg, 0).bfloat16().train()
    layer.mlp._fp8_columns = False
    for i, linear in enumerate(decoder.projections(layer)):
        shard_linear(linear, "colwise" if i < 6 else "rowwise", mesh)
    assert decoder.install_decoder(SimpleNamespace(config=cfg, layers=[layer]), mesh, _norm, 0)
    cfg._attn_implementation = "eager"
    layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
    x = torch.randn(1, 9, 64, dtype=torch.bfloat16, requires_grad=True)
    pos = torch.randn(1, 9, 128)
    rotary = (pos.cos().bfloat16(), pos.sin().bfloat16()) if sliding else None
    mask = torch.ones(1, 1, 9, 9, dtype=x.dtype).triu(1) * -1e4
    seed = torch.randn_like(x)
    params = (x, *layer.parameters())

    def down(g, u, w):
        return F.linear(F.silu(g) * u, w)

    with (
        patch.object(decoder.GatedDown, "apply", down),
        patch.object(decoder, "decoder", wraps=decoder.decoder) as call,
    ):
        layer.gradient_checkpointing = False
        y = layer(x, position_embeddings=rotary, attention_mask=mask)
        gradients = torch.autograd.grad(y, params, seed)
        assert call.call_count == 1
        layer.gradient_checkpointing = True
        z = layer(x, position_embeddings=rotary, attention_mask=mask)
        _same(z, y)
        actual = torch.autograd.grad(z, params, seed)
        assert call.call_count == 3
        for observed, expected in zip(actual, gradients, strict=True):
            _same(observed, expected)


def _worker(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        for seed in (42, 125, 2026):
            torch.manual_seed(seed)
            for n in (0, 1, 7, 16, 19, 40):
                _loss_case(mesh, rank, n, 4)
            if seed == 42:
                for length in (768, 1024, 1536, 2048, 3072, 4096, 5120, 6144):
                    _loss_case(mesh, rank, length - 1, 512)
            for sliding in (True, False):
                _decoder_case(mesh, sliding)
    finally:
        dist.destroy_process_group()


def test_bf16_two_ranks(tmp_path):
    torch.multiprocessing.start_processes(_worker, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


def test_graph_recompute_does_not_read_the_next_layer():
    x, w, saved, y, dy, dx, dw = torch.empty(7, 16, dtype=torch.bfloat16).unbind()
    calls = []

    def forward():
        calls.append(1)
        saved.copy_(x * w)
        y.copy_(saved.square())

    def backward():
        dx.copy_((2 * saved * dy) * w)
        dw.copy_((2 * saved * dy) * x)

    graph = SimpleNamespace(
        inputs=(x, w),
        saved=(saved,),
        output=y,
        dy=dy,
        grads=(dx, dw),
        forward_graph=SimpleNamespace(replay=forward),
        backward_graph=SimpleNamespace(replay=backward),
    )
    inputs = [torch.randn(16, dtype=x.dtype, requires_grad=True) for _ in range(4)]
    first = replay._Recompute.apply(graph, *inputs[:2])
    second = replay._Layer.apply(graph, *inputs[2:])
    expected = (inputs[0] * inputs[1]).square() + (inputs[2] * inputs[3]).square()
    _same(first + second, expected)
    for a, b in zip(
        torch.autograd.grad((first + second).sum(), inputs), torch.autograd.grad(expected.sum(), inputs), strict=True
    ):
        _same(a, b)
    assert len(calls) == 3


@pytest.mark.parametrize(
    "length,allowed",
    [
        (1024, True),
        (2048, True),
        (4096, True),
        (7168, True),
        (8192, True),
        (16384, False),
        (32768, False),
        (1033, False),
    ],
)
def test_fp8_budget(length, allowed):
    assert projections.fp8_shape(length, 6656, 9984) is allowed
    if allowed:
        assert projections.fp8_workspace(length, 6656, 9984) <= projections.FP8_RESERVE
    assert not projections.fp8_shape(length, 6656, 9985)
    assert not projections.fp8_shape(length, 65536, 65536)


@pytest.mark.parametrize("length", [768, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 32768])
@pytest.mark.parametrize("veto", [False, True])
def test_rank_can_veto_graph(monkeypatch, length, veto):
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
        _muse_graph_length=length if length <= 4096 else 0,
    )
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

    def minimum(v, op):
        assert op == dist.ReduceOp.MIN
        if veto:
            v[-1] = 0

    monkeypatch.setattr(dist, "all_reduce", minimum)
    args = SimpleNamespace(per_device_train_batch_size=1, max_length=length)
    kept, _ = adapt(model, args, SimpleNamespace(layer_recompute_bytes=length * 128000), (1, length, 2))
    assert bool(model._muse_trial) == (length <= 4096 and not veto)
    assert not any(layer._muse_capture for layer in layers)
    assert kept


@pytest.mark.parametrize("padded", [True, False])
def test_mask_in_worker(padded):
    labels = torch.tensor([[2, 3, -100, 4]])
    mask = torch.tensor([[1, 1, 1, int(not padded)]])
    batch = loss.collate_with_rows(lambda _: {"labels": labels, "attention_mask": mask}, [])
    assert batch["_muse_unpadded"] is not padded and batch["attention_mask"] is mask
    assert batch["_muse_target_rows"].tolist() == [0, 2]


def test_async_norm_join(monkeypatch):
    clip = GradientClippingMixin()
    clip.model = SimpleNamespace(_halo_muse_text_sft=True)
    clip._device_mesh = object()
    clip._pp_stage_group = "world"
    calls = []

    def reduce(x, group, async_op):
        assert async_op
        calls.append(group)

        def wait():
            assert len(calls) == 3
            x.mul_(2)

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    with (
        patch("halo.trainers.parallelism.grad_clipping.tp_group", return_value="tp"),
        patch("halo.trainers.parallelism.grad_clipping.dp_group", return_value="dp"),
    ):
        result = clip._reduce_shard_norm_buckets(*(torch.tensor(i) for i in (3.0, 5.0, 7.0)))
    assert calls == ["tp", "world", "dp"] and result == 30.0


def test_replay_lifetime_and_long_shape(monkeypatch):
    monkeypatch.setattr(runtime, "_active", {"fused_clip_adamw": object()})
    callback = MuseMemoryCallback()
    layer = SimpleNamespace(gradient_checkpointing=False, _muse_capture=True)
    graphs = SimpleNamespace(graphs={1024: object()}, stream=object())
    text = SimpleNamespace(layers=[layer], _muse_replay=graphs)
    model = SimpleNamespace(model=SimpleNamespace(language_model=text), _muse_graph_length=1024)
    callback.retained = [layer]
    callback.on_train_end(None, None, None, model)
    assert layer.gradient_checkpointing and not layer._muse_capture
    assert graphs.stream is None and not graphs.graphs
    assert not runtime._active
    callback.on_step_begin(SimpleNamespace(max_length=8192), None, None, model)
    assert callback.probe is None


@pytest.mark.parametrize("ms,miss,keep", [(96, False, True), (99, False, False), (75, True, False)])
def test_one_graph_trial_per_run(monkeypatch, ms, miss, keep):
    times = iter([100, ms])
    syncs = []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            syncs.append(1)

        def elapsed_time(self, end):
            return next(times)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 0)
    monkeypatch.setattr("halo.callbacks.muse_memory.peak_limit", lambda d: 100)
    monkeypatch.setattr(dist, "all_reduce", lambda t, op: None)
    callback = MuseMemoryCallback()
    callback.steps = 2
    layers = [SimpleNamespace(gradient_checkpointing=False, _muse_capture=False) for _ in range(6)]
    callback.retained, callback.price = layers[:], 10
    graphs = SimpleNamespace(graphs={}, stream=object(), storage_bytes=lambda growth: growth)
    text = SimpleNamespace(layers=layers, _muse_replay=graphs)
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=text),
        _muse_graph_length=1024,
        parameters=lambda: iter([torch.tensor(0)]),
        _muse_trial=ReplayBudget(60, 40, 10, 2),
        _muse_selective=False,
    )
    args = SimpleNamespace(max_length=1024, per_device_train_batch_size=1)
    for enabled in [False, True, True, keep]:
        callback.on_step_begin(args, None, None, model)
        assert all(layer._muse_capture == enabled for layer in layers)
        assert sum(not layer.gradient_checkpointing for layer in layers) == (2 if enabled else 6)
        if callback.steps == 3:
            model._muse_step_layout = (1, 1024, True)
        if enabled:
            graphs.graphs[1024] = object()
            graphs.calls = len(layers) - int(miss and callback.steps == 5)
        callback.on_step_end(args, None, None, model)
    assert syncs == [1] and bool(graphs.graphs) == keep


@pytest.mark.parametrize(
    "length,batch,fp8,lowp",
    [
        (768, 1, False, False),
        (1024, 1, False, False),
        (1536, 1, False, False),
        (3072, 1, False, False),
        (4095, 1, False, False),
        (4097, 1, False, False),
        (5120, 1, False, False),
        (6144, 1, False, False),
        (4096, 1, False, False),
        (1024, 7, False, False),
        (8192, 1, False, False),
        (2048, 3, False, False),
        (32768, 1, False, False),
        (4096, 1, True, True),
        (16384, 1, True, False),
    ],
)
def test_install_policy(monkeypatch, length, batch, fp8, lowp):
    # Model metadata only. No parameter storage or device context.
    mesh = SimpleNamespace(ndim=1, size=lambda: 2)
    weight = SimpleNamespace(device_mesh=mesh, placements=[SimpleNamespace(is_shard=lambda dim: dim == 0)])
    linear = SimpleNamespace(weight=weight, bias=None)
    setattr(linear, sft.TP_OUTPUT_SHARD_SIZE_ATTR, 2)
    mlp = SimpleNamespace(gate_proj=linear, up_proj=linear)
    cfg = SimpleNamespace(
        hidden_activation="silu",
        final_logit_softcapping=20,
        hidden_size=6656,
        intermediate_size=19968,
        vocab_size=202048,
        head_dim=128,
        num_attention_heads=32,
        num_key_value_heads=2,
        num_hidden_layers=52,
        attention_dropout=0.0,
        attention_bias=False,
        _attn_implementation="flash_attention_2",
    )
    text = SimpleNamespace(modules=lambda: (), layers=[SimpleNamespace(mlp=mlp)])
    model = type("MuseGlimmerForConditionalGeneration", (), {})()
    model.lm_head = linear
    model.model = SimpleNamespace(language_model=text)
    model.config = SimpleNamespace(text_config=cfg)
    args = SimpleNamespace(
        max_length=length,
        per_device_train_batch_size=batch,
        bf16=True,
        use_liger_kernel=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        gradient_accumulation_steps=1,
        loss_type="nll",
    )
    pc = SimpleNamespace(
        tp_size=2,
        cp_size=1,
        data_parallel_size=4,
        world_size=8,
        fsdp_reshard_after_forward=False,
        ep_group_size=1,
        pp_size=1,
        lowp=SimpleNamespace(enabled=False),
    )
    monkeypatch.setattr(sft, "DTensor", SimpleNamespace)
    monkeypatch.setattr(sft, "runs_local_forward", lambda p: True)
    monkeypatch.setattr(sft, "install_rotary", lambda module: None)
    monkeypatch.setattr(sft, "install_decoder", lambda *a: True)
    monkeypatch.setattr(sft, "bind_head", lambda m: None)
    monkeypatch.setattr(DeviceCapabilities, "probe", lambda: DeviceCapabilities(9, 0, 132, 100, 90, True))
    monkeypatch.delenv("HALO_MUSE_DECODER_GRAPH", raising=False)
    monkeypatch.delenv("HALO_MUSE_FP8_COLUMNS", raising=False)
    monkeypatch.setenv("HALO_OPT_META_FP8", str(int(fp8)))
    warmed = []
    monkeypatch.delenv("HALO_CUDA_NVRTC", raising=False)
    monkeypatch.setattr(sft, "warm_training", lambda unit, check, vote, **extra: warmed.append((unit, check, set(extra))))
    assert sft.install(model, args, pc)
    extra = set() if length * batch > 4096 else {"softcap"}
    assert warmed == ([] if lowp else [("fused_rmsnorm_swiglu", sft.check_activation, extra)])
    assert model._muse_graph_length == (0 if lowp else length) and model._muse_fp8 == lowp
    assert model._muse_prefetch_two == (length * batch <= 4096)
    assert mlp._paired_columns and mlp._fp8_columns == mlp._fp8_down == lowp
    assert mlp.forward.__self__ is mlp
    streaming = length * batch > 4096
    assert model._muse_stream == streaming
    assert model._muse_selective == (streaming and not lowp)
    cfg._attn_implementation = "flash_attention_3"
    assert sft._install(model, args, pc)
    cfg._attn_implementation = "flash_attention_2"
    pc.world_size, pc.data_parallel_size = 2, 1
    assert sft._install(model, args, pc) and not model._muse_selective
    monkeypatch.setenv("HALO_OPT_META_FP8", "0")
    cfg._attn_implementation = "flash_attention_4"
    for major, minor, p2p in [(10, 0, True), (10, 3, True), (12, 0, False)]:
        monkeypatch.setattr(
            DeviceCapabilities, "probe", lambda a=major, b=minor, p=p2p: DeviceCapabilities(a, b, 128, 100, 90, p)
        )
        assert sft._install(model, args, pc)
        assert model._muse_graph_length == (length if p2p else 0)
        assert model._halo_muse_text_sft and not model._muse_fp8
    warmed.clear()
    monkeypatch.setenv("HALO_CUDA_NVRTC", "0")
    assert sft.install(model, args, pc) and not warmed
    cfg.vocab_size -= 1
    assert not sft._install(model, args, pc)


@pytest.mark.parametrize("centered", [False, True])
def test_native_norm_preserves_muse_rounding(centered):
    module = muse.MuseGlimmerTextCenteredRMSNorm(16) if centered else muse.MuseGlimmerRMSNorm(with_scale=False)
    module = module.to(torch.bfloat16)
    x = torch.randn(3, 9, 16, dtype=torch.bfloat16, requires_grad=True)
    if centered:
        torch.nn.init.normal_(module.weight)
    got = sft.portable_rmsnorm(x, getattr(module, "weight", None), eps=module.eps, weight_offset=1.0)
    expected = module(x)
    assert torch.equal(got, expected)
    args = (x, *module.parameters())
    dy = torch.randn_like(x)
    for a, b in zip(torch.autograd.grad(got, args, dy), torch.autograd.grad(expected, args, dy), strict=True):
        assert torch.equal(a, b)


def test_dense_replay_guards(monkeypatch):
    replay = DecoderReplay(3072, 3)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(3, 3072, 128), requires_grad=True)
    w = SimpleNamespace(dtype=x.dtype, requires_grad=True)
    rot = SimpleNamespace(dtype=x.dtype, shape=(1, 3072, 128), requires_grad=False)
    assert replay.supports(x, (w,), (rot, rot), {"use_cache": False})
    assert not replay.supports(x, (w,), (), {"cu_seq_lens_q": torch.tensor([0, 17, 3072])})
    assert not replay.supports(x, (w,), (), {"use_cache": True})
    x.shape = (2, 3072, 128)
    assert not replay.supports(x, (w,), (), {})


@pytest.mark.parametrize("growth,miss", [(50, False), (25, False), (10, True)])
def test_recheck_pool_and_capture_vote(monkeypatch, growth, miss):
    layers = [SimpleNamespace(gradient_checkpointing=True, _muse_capture=True) for _ in range(6)]
    graphs = SimpleNamespace(graphs={1: object()}, stream=object(), calls=6, storage_bytes=lambda growth: growth)
    text = SimpleNamespace(layers=layers, _muse_replay=graphs)
    model = SimpleNamespace(
        model=SimpleNamespace(language_model=text),
        parameters=lambda: iter([torch.tensor(0)]),
        _muse_trial=ReplayBudget(60, 10, 10, 2),
        _muse_selective=False,
    )
    cb = MuseMemoryCallback()
    cb.before, cb.eager_count, cb.trial = 0, 6, [1]
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d: growth)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d: 0)
    monkeypatch.setattr("halo.callbacks.muse_memory.peak_limit", lambda d: 60)

    def vote(values, op):
        assert op == dist.ReduceOp.MAX
        if miss:
            values[1] = 1

    monkeypatch.setattr(dist, "all_reduce", vote)
    cb._capture_complete(model)
    if growth == 50 or miss:
        assert cb.trial is None and not graphs.graphs and len(cb.active) == 6
        assert not any(layer._muse_capture for layer in layers)
    else:
        assert cb.trial and graphs.graphs and len(cb.active) == 2
        assert model._muse_trial.pool == growth


def test_graph_pool_charges_idle_storage_once(monkeypatch):
    replay = DecoderReplay(12288)
    first = SimpleNamespace(pool=lambda: (1, 0))
    second = SimpleNamespace(pool=lambda: (2, 0))
    replay.graphs = {
        "a": SimpleNamespace(forward_graph=first, backward_graph=second),
        "b": SimpleNamespace(forward_graph=second, backward_graph=second),
    }

    def snapshot(mempool_id, include_traces):
        assert not include_traces
        return [{"allocated_size": 15, "total_size": 20 * mempool_id[0]}]

    monkeypatch.setattr(torch.cuda, "memory_snapshot", snapshot)
    assert replay.storage_bytes(40) == 70
    assert replay.storage_bytes(-10) == 60


@pytest.mark.parametrize("peer", [False, True])
def test_eager_layout_mismatch_vetoes_trial(monkeypatch, peer):
    callback = MuseMemoryCallback()
    callback.steps, callback.trial = 3, [None, SimpleNamespace(record=lambda: None)]
    model = SimpleNamespace(
        parameters=lambda: iter([torch.tensor(0)]),
        _muse_step_layout=(1, 3072 if peer else 2000, True),
    )

    def vote(value, op):
        assert op == dist.ReduceOp.MAX and value.item() == int(not peer)
        value.fill_(1)

    monkeypatch.setattr(dist, "all_reduce", vote)
    callback.on_step_end(SimpleNamespace(per_device_train_batch_size=1, max_length=3072), None, None, model)
    assert callback.trial is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
