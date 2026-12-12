"""CPU checks of GDN graph dispatch, workspace ownership, and replay ordering."""

import gc
from contextlib import contextmanager, nullcontext
from functools import partial
from types import SimpleNamespace
from weakref import ref

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels import gdn_cuda_graph as gdn
from halo.models import gated_delta_recompute as recompute
from halo.models.gradient_checkpointing import scoped_checkpoint_func


class _Tensor:
    def __init__(self, value, device="cuda:0"):
        self.value = value
        self.device = torch.device(device)
        self.dtype = value.dtype
        self.shape = value.shape
        self.ndim = value.ndim
        self.is_cuda = self.device.type == "cuda"

    def copy_(self, src):
        self.value.copy_(src.value)

    def clone(self):
        return _Tensor(self.value.clone(), self.device)

    def is_contiguous(self):
        return self.value.is_contiguous()

    def is_neg(self):
        return self.value.is_neg()

    def is_conj(self):
        return self.value.is_conj()


class _Cuda:
    def __init__(self):
        self.calls = []
        self.capturing = False
        self.work = None
        self.caller = self.Stream()
        self.active = self.caller

    def device(self, device):
        return nullcontext()

    def is_current_stream_capturing(self):
        return self.capturing or self.work is not None

    def Stream(self):
        return SimpleNamespace(
            wait_stream=lambda stream: self.calls.append("wait_stream"),
            wait_event=lambda event: self.calls.append("wait_event"),
        )

    def Event(self):
        return SimpleNamespace(
            record=lambda: self.calls.append("record"),
            synchronize=lambda: self.calls.append("synchronize"),
        )

    def current_stream(self):
        return self.active

    @contextmanager
    def stream(self, stream):
        previous, self.active = self.active, stream
        try:
            yield
        finally:
            self.active = previous

    def CUDAGraph(self):
        graph = SimpleNamespace(work=[], pool=object)

        def replay():
            self.calls.append("replay")
            for op in graph.work:
                op()

        graph.replay = replay
        return graph

    @contextmanager
    def graph(self, graph, stream, pool=None):
        self.calls.append(("capture", pool is not None))
        self.work = graph.work
        with self.stream(stream):
            try:
                yield
            finally:
                self.work = None

    def kernel(self, output, operation):
        assert self.active is not self.caller
        self.calls.append("warm" if self.work is None else "trace")

        def launch():
            output.value.copy_(operation())

        if self.work is None:
            launch()
        else:
            self.work.append(launch)


@pytest.fixture
def graph_pool(monkeypatch):
    cuda = _Cuda()
    monkeypatch.setenv("HALO_OPT_GDN_CUDA_GRAPH", "1")
    monkeypatch.setattr(
        gdn,
        "torch",
        SimpleNamespace(
            cuda=cuda,
            Tensor=_Tensor,
            nn=torch.nn,
            bfloat16=torch.bfloat16,
            contiguous_format=torch.contiguous_format,
            is_grad_enabled=torch.is_grad_enabled,
            is_inference_mode_enabled=torch.is_inference_mode_enabled,
            empty_like=lambda x, **kwargs: _Tensor(torch.empty_like(x.value, **kwargs), x.device),
            ones_like=lambda x: _Tensor(torch.ones_like(x.value), x.device),
        ),
    )
    pool = gdn.GdnCudaGraphPool()

    def forward(x, weight):
        result = _Tensor(torch.empty_like(x.value), x.device)
        cuda.kernel(result, lambda: x.value * weight.value)
        return (result,)

    def backward(inputs, state, dy):
        x, weight = inputs
        result = _Tensor(torch.empty_like(x.value), x.device)
        cuda.kernel(result, lambda: state[0].value + dy.value * weight.value)
        return result, None

    def replay(inputs, *, mode=(0.125, 64, True), recompute=False, prepare=None):
        return pool.replay_forward(inputs, mode, forward, backward, recompute=recompute, prepare=prepare)

    return pool, cuda, replay


def _inputs(value, weight, *, shape=(1, 64, 1, 8), dtype=torch.bfloat16, device="cuda:0"):
    return _Tensor(torch.full(shape, value, dtype=dtype), device), _Tensor(torch.tensor(weight), device)


def _eligible(q, **kwargs):
    options = {
        "cu_seqlens": None,
        "cu_seqlens_cpu": None,
        "chunk_indices": None,
        "initial_state": None,
        "output_final_state": False,
        "cp_context": None,
    }
    options.update(kwargs)
    return gdn.supports_gdn_cuda_graph(q, **options)


@pytest.mark.parametrize(
    "metadata",
    [
        {"cu_seqlens": torch.tensor([0, 64])},
        {"cu_seqlens": torch.tensor([0, 31, 64])},
        {"cu_seqlens_cpu": torch.tensor([0, 64])},
        {"chunk_indices": torch.tensor([[0, 0]])},
        {"initial_state": torch.zeros(1)},
        {"output_final_state": True},
        {"cp_context": object()},
    ],
)
def test_sequence_metadata_uses_eager(graph_pool, metadata):
    q, _ = _inputs(2, 3)
    assert _eligible(q)
    assert not _eligible(q, **metadata)


def test_flag_and_unsupported_shapes_bypass_graphs(graph_pool, monkeypatch):
    _, cuda, replay = graph_pool
    inputs = _inputs(2, 3)
    monkeypatch.delenv("HALO_OPT_GDN_CUDA_GRAPH")
    assert _eligible(inputs[0])
    monkeypatch.setenv("HALO_OPT_GDN_CUDA_GRAPH", "0")
    assert not _eligible(inputs[0])
    assert replay(inputs) is None
    monkeypatch.delenv("HALO_OPT_GDN_CUDA_GRAPH")
    assert not _eligible(_inputs(2, 3, device="cpu")[0])
    assert _eligible(_inputs(2, 3, shape=(1, 2049, 1, 8))[0])
    assert not _eligible(_inputs(2, 3, shape=(1, 2049, 16, 128))[0])
    assert not _eligible(_inputs(2, 3, dtype=torch.float32)[0])
    cuda.capturing = True
    assert replay(inputs) is None
    assert cuda.calls == []


@pytest.mark.parametrize("batch_copies", [False, True])
def test_stage_seven_inputs_matches_scalar_bytes_across_layers(monkeypatch, batch_copies):
    monkeypatch.setenv("HALO_OPT_GDN_FOREACH_COPY", str(int(batch_copies)))
    native_foreach_copy = torch._foreach_copy_
    calls = []

    def foreach_copy(destinations, sources):
        calls.append(tuple(sources))
        return native_foreach_copy(destinations, sources)

    monkeypatch.setattr(torch, "_foreach_copy_", foreach_copy)
    pair = gdn._GdnGraphPair.__new__(gdn._GdnGraphPair)
    dtypes = (torch.bfloat16,) * 4 + (torch.float32,) * 3
    pair.inputs = tuple(torch.empty((3, 4), dtype=dtype) for dtype in dtypes)
    for seed in (11, 19):
        rng = torch.Generator().manual_seed(seed)
        sources = tuple(
            torch.randint(-32768, 32768, (3, 4), dtype=torch.int16, generator=rng).view(dtype)
            if dtype == torch.bfloat16
            else torch.randn((3, 4), dtype=dtype, generator=rng)
            for dtype in dtypes
        )
        # A compatible shape can still require a scalar copy for its strides or dtype.
        strided = sources[2].repeat_interleave(2, dim=-1)[:, ::2]
        sources = (*sources[:2], strided, *sources[3:6], sources[6].double())
        expected = tuple(torch.empty_like(dest).copy_(src) for dest, src in zip(pair.inputs, sources, strict=True))
        calls.clear()
        pair.stage(sources)
        assert [[id(src) for src in batch] for batch in calls] == (
            [[id(sources[i]) for i in indices] for indices in ((0, 1, 3), (4, 5))] if batch_copies else []
        )
        for staged, scalar in zip(pair.inputs, expected, strict=True):
            assert torch.equal(staged.view(torch.uint8), scalar.view(torch.uint8))


def test_layers_share_graph_pair_and_keep_independent_outputs(graph_pool):
    pool, cuda, replay = graph_pool
    original, _ = replay(_inputs(2, 3))
    recomputed, lease = replay(_inputs(5, 7), recompute=True)
    assert replay(_inputs(11, 13)) is None
    with torch.no_grad():
        grads = pool.replay_backward(lease, _inputs(2, 1)[0])
    later, next_lease = replay(_inputs(11, 13), recompute=True)
    with torch.no_grad():
        next_grads = pool.replay_backward(next_lease, _inputs(3, 1)[0])
    assert torch.all(original.value == 6)
    assert torch.all(recomputed.value == 35)
    assert torch.all(later.value == 143)
    assert torch.all(grads[0].value == 49)
    assert torch.all(next_grads[0].value == 182)
    assert grads[1] is None
    assert [x for x in cuda.calls if isinstance(x, tuple)] == [("capture", False), ("capture", True)]
    assert cuda.calls[:6] == ["wait_stream", "warm", "warm", "warm", "warm", "wait_stream"]
    assert cuda.calls.count("wait_event") == 4
    assert cuda.calls.count("record") == 5


@pytest.mark.parametrize(
    "shape,dtype,mode",
    [
        ((1, 65, 1, 8), torch.bfloat16, (0.125, 64, True)),
        ((1, 64, 1, 8), torch.float32, (0.125, 64, True)),
        ((1, 64, 1, 8), torch.bfloat16, (0.25, 64, True)),
    ],
)
def test_signature_changes_do_not_allocate_another_workspace(graph_pool, shape, dtype, mode):
    _, cuda, replay = graph_pool
    assert replay(_inputs(2, 3)) is not None
    previous_calls = list(cuda.calls)

    def prepare(inputs):
        pytest.fail("Eager fallback should leave preprocessing to the eager path")

    assert replay(_inputs(5, 7, shape=shape, dtype=dtype), mode=mode, prepare=prepare) is None
    assert cuda.calls == previous_calls
    assert replay(_inputs(11, 13)) is not None


def test_device_has_its_own_pair_and_strides_do_not_change_the_key(graph_pool):
    _, cuda, replay = graph_pool
    inputs = _inputs(2, 3)
    value, weight = inputs
    assert replay(inputs) is not None
    strided = _Tensor(torch.full((1, 64, 1, 16), 5, dtype=value.dtype)[..., ::2])
    assert not strided.value.is_contiguous()
    output, _ = replay((strided, weight))
    assert torch.all(output.value == 15)
    other, _ = replay(_inputs(7, 11, device="cuda:1"))
    assert torch.all(other.value == 77)
    assert cuda.calls.count(("capture", False)) == 2
    assert cuda.calls.count(("capture", True)) == 2


def test_backward_inside_external_capture_releases_the_lease(graph_pool):
    pool, cuda, replay = graph_pool
    assert replay(_inputs(2, 3), recompute=True) is None
    assert cuda.calls == []
    replay(_inputs(2, 3))
    _, lease = replay(_inputs(2, 3), recompute=True)
    cuda.capturing = True
    with torch.no_grad():
        assert pool.replay_backward(lease, _inputs(5, 7)[0]) is None
    assert cuda.calls.count("replay") == 2
    cuda.capturing = False
    assert replay(_inputs(11, 13)) is not None


def test_abandoned_recompute_releases_lease_and_clear_drops_workspace(graph_pool):
    pool, cuda, replay = graph_pool
    replay(_inputs(2, 3))
    inputs = _inputs(2, 3)
    source_refs = tuple(ref(x) for x in inputs)
    output, lease = replay(inputs, recompute=True)
    with pytest.raises(RuntimeError, match="recompute state is in use"):
        pool.clear()
    del inputs, lease
    gc.collect()
    assert all(source() is None for source in source_refs)
    assert replay(_inputs(5, 7)) is not None

    workspace = ref(pool._entries[torch.device("cuda:0")][1])
    pool.clear()
    gc.collect()
    assert workspace() is None
    assert cuda.calls[-1] == "synchronize"
    assert torch.all(output.value == 6)
    assert replay(_inputs(11, 13, shape=(1, 128, 1, 8))) is not None


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_only_reentrant_original_forward_enables_graph_recompute(monkeypatch, use_reentrant):
    calls = []

    def chunk_apply(q, k, v, *args):
        calls.append(("apply", recompute._graph_recompute.get()))
        return v.square(), None

    def replay(gdc, inputs, scale, chunk_size, *, recompute, prepare):
        assert recompute is False
        calls.append(("graph", torch.is_grad_enabled()))
        return prepare(inputs)[2].square(), None

    class GatedDeltaNet:
        def forward(self, *args, **kwargs):
            pytest.fail("Expected the fused gate path")

    chunk = SimpleNamespace(
        chunk_gated_delta_rule=object(),
        l2norm_fwd=lambda x: (x, None),
        ChunkGatedDeltaRuleFunction=SimpleNamespace(apply=chunk_apply),
    )
    modeling = SimpleNamespace(
        Qwen3_5MoeGatedDeltaNet=GatedDeltaNet,
        torch_chunk_gated_delta_rule=chunk.chunk_gated_delta_rule,
        apply_mask_to_padding_states=lambda x, mask: x,
        causal_conv1d_fn=lambda x, *args, **kwargs: x,
    )
    modules = {
        "fla.ops.gated_delta_rule.chunk": chunk,
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe": modeling,
    }
    monkeypatch.setattr(recompute, "importlib", SimpleNamespace(import_module=modules.__getitem__))
    monkeypatch.setattr(recompute, "patch_layer_forward", lambda cls, fn: setattr(cls, "forward", fn))
    monkeypatch.setattr(recompute, "_replay_gdn_forward", replay)
    monkeypatch.setattr(recompute, "supports_gdn_cuda_graph", lambda *args, **kwargs: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setenv("HALO_OPT_GDN_CUDA_GRAPH", "1")
    monkeypatch.setenv("HALO_OPT_GDN_FUSED_GATE", "1")
    monkeypatch.setenv("HALO_OPT_GDN_FUSED_BETA", "0")
    monkeypatch.setenv("HALO_OPT_GDN_RECOMPUTE_HANDOFF", "1")
    assert recompute.patch_qwen35_gdn_fused_gate()

    layer = GatedDeltaNet()
    layer.head_k_dim = layer.head_v_dim = layer.key_dim = 1
    layer.value_dim = 2
    layer.A_log = layer.dt_bias = torch.zeros(2)
    layer.activation = "silu"
    layer.conv1d = SimpleNamespace(weight=torch.zeros(4, 1, 1), bias=None)
    layer.in_proj_qkv = layer.out_proj = torch.nn.Identity()
    layer.in_proj_a = layer.in_proj_b = layer.in_proj_z = lambda x: x[..., -2:]
    layer.norm = lambda x, z: x
    x = torch.randn(1, 4, 4, requires_grad=True)
    run_checkpoint = scoped_checkpoint_func(partial(checkpoint, use_reentrant=use_reentrant))
    out = run_checkpoint(layer.forward, x)
    out.sum().backward()

    torch.testing.assert_close(out, x[..., -2:].square(), rtol=0, atol=0)
    torch.testing.assert_close(x.grad[..., -2:], 2 * x[..., -2:], rtol=0, atol=0)
    torch.testing.assert_close(x.grad[..., :2], torch.zeros_like(x.grad[..., :2]), rtol=0, atol=0)
    assert calls == ([("graph", False), ("apply", True)] if use_reentrant else [("apply", False)] * 2)
    assert recompute._graph_recompute.get() is False


@pytest.mark.parametrize(
    "rows,width,expected", [(1024, 2048, "native"), (2048, 2048, "triton"), (2048, 256, "triton")]
)
def test_rmsnorm_dispatch_keeps_native_for_short_wide_batches(monkeypatch, rows, width, expected):
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(recompute, "qwen35_native_rmsnorm_forward", lambda self, x: "native")
    monkeypatch.setattr(recompute._Qwen35ZeroCenteredRMSNormFn, "apply", lambda x, w, eps: "triton")
    monkeypatch.setenv("HALO_OPT_QWEN35_TRITON_RMSNORM", "1")
    norm = SimpleNamespace(weight=torch.empty(width), eps=1e-6)
    assert recompute.qwen35_rmsnorm_forward(norm, torch.empty(1, rows, width, dtype=torch.bfloat16)) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
