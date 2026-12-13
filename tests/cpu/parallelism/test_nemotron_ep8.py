"""Checkpoint, collective order, BF16 gradient and packed-weight budget tests for Lightning."""

import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils.checkpoint import checkpoint

from halo.callbacks import nemotron_checkpointing
from halo.callbacks.nemotron_checkpointing import NemotronCheckpointing, overlap_workspace
from halo.distributed.expert_parallel.deepep import dispatcher
from halo.distributed.expert_parallel.families import nemotron_backward, nemotron_h
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import ep8_fp8, nemotron_experts
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import build_routing_sort_plan
from halo.models.gradient_checkpointing import RecomputeScope, scoped_checkpoint_func
from halo.models.nemotron_sac import mode
from tests.cpu.kernels.test_cuda_epilogues import _HostModule


class _LocalBackend:
    supports_async_dispatch_backward = True

    def __init__(self, selected):
        self.selected = selected
        self.events = []

    def combine_forward(self, x, weights, handle):
        self.events.append("combine")
        return x.new_zeros(handle, x.size(1)).index_copy_(0, self.selected, x)

    def combine_backward(self, grad, handle):
        self.events.append("reverse dispatch")
        return grad[self.selected]

    def dispatch_backward(self, x, weights, handle):
        self.events.append("ordered return")
        dx = x.new_zeros(handle, x.size(1)).index_copy_(0, self.selected, x)
        dw = weights.new_zeros(handle, weights.size(1)).index_copy_(0, self.selected, weights)
        return dx, dw

    def dispatch_backward_async(self, x, weights, handle):
        self.events.append("return")
        dx = x.new_zeros(handle, x.size(1)).index_copy_(0, self.selected, x)
        dw = weights.new_zeros(handle, weights.size(1)).index_copy_(0, self.selected, weights)
        return dx, dw, self

    def current_stream_wait(self):
        self.events.append("wait")


def _layer(backend, up, down):
    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    torch.nn.Module.__init__(layer)
    layer.up_proj, layer.down_proj = up, down
    layer.dispatcher = SimpleNamespace(backend=backend)
    layer._lowp_weight_cacheable = False
    layer.experts_per_rank, layer.top_k = 16, 6
    layer._uses_expert_replay = lambda *args: True
    return layer


@pytest.mark.parametrize("source", ["fused", "index_select", "alias"])
@pytest.mark.parametrize(
    "execution,retain",
    [("reentrant", i) for i in range(4)] + [("nonreentrant", 0), ("direct", 4), ("no_grad", 4)],
)
def test_sorted_row_lifetime(monkeypatch, source, execution, retain):
    """Observe both the tensor and its storage before ReLU² and at entry to the down projection."""
    torch.manual_seed(53)
    x = torch.randn(7, 16, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.rand(7, 6, requires_grad=True)
    up = torch.randn(16, 16, 8, dtype=x.dtype, requires_grad=True)
    down = torch.randn(16, 8, 16, dtype=x.dtype, requires_grad=True)
    layer = _layer(_LocalBackend(torch.arange(len(x))), up, down)
    ids = torch.full((len(x), 6), -1, dtype=torch.long)
    ids[1:, 0] = 0
    counts = (len(x) - 1,) + (0,) * 15
    if source == "fused":
        monkeypatch.setattr(nemotron_experts, "warmed", lambda *_: _HostModule())
    elif source == "alias":
        # A nonzero offset changes the data pointer without changing the storage.
        def receive(tokens, *args):
            return build_routing_sort_plan(*args), tokens[1:]

        monkeypatch.setattr(nemotron_h, "receive_plan", receive)

    project, activate = nemotron_backward._project, nemotron_backward.expert_activation
    observations = []
    refs = None

    def observe(stage):
        if refs is not None:
            tensor, storage = refs
            observations.append((stage, tensor() is None, storage.expired()))

    def projection(rows, bank, ends, fp8, cacheable, transpose=False):
        nonlocal refs
        if not transpose and bank is up:
            refs = weakref.ref(rows), StorageWeakRef(rows.untyped_storage())
        elif not transpose and bank is down:
            observe("down")
            refs = None
        return project(rows, bank, ends, fp8, cacheable, transpose)

    def activation(pre):
        observe("relu")
        return activate(pre)

    monkeypatch.setattr(nemotron_backward, "_project", projection)
    monkeypatch.setattr(nemotron_backward, "expert_activation", activation)

    def block(hidden, gates):
        return layer._received_compute_combine(
            hidden, gates, hidden.detach(), ids, gates.detach(), len(x), counts, x.dtype
        )

    token = mode.set(retain)
    try:
        if execution == "no_grad":
            with torch.no_grad():
                block(x, weights)
        elif execution == "direct":
            block(x, weights).sum().backward()
        else:
            y = scoped_checkpoint_func(checkpoint)(block, x, weights, use_reentrant=execution == "reentrant")
            y.sum().backward()
    finally:
        mode.reset(token)
    release = execution == "reentrant" and retain < 2 and source != "alias"
    expected = [("relu", release, release), ("down", release, release)]
    if execution in ("reentrant", "nonreentrant") and retain < 2:
        expected.extend([("relu", False, False), ("down", False, False)])
    assert observations == expected


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("retain", range(4))
@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("ordered", [False, True])
def test_ep8_replay(seed, retain, reentrant, ordered):
    """Route top-6 over all 128 experts, group by rank and check each local contribution before the sum."""
    torch.manual_seed(seed)
    x = torch.randn(19, 16, dtype=torch.bfloat16, requires_grad=True)
    scores = torch.randn(19, 128).sigmoid()
    values, ids = scores.topk(6, sorted=False)
    weights = (values / values.sum(1, keepdim=True) * 2.5).requires_grad_()
    dy = torch.randn_like(x)
    for rank in range(8):
        local = ids - rank * 16
        local = local.masked_fill((local < 0) | (local >= 16), -1)
        selected = (local >= 0).any(1).nonzero().flatten()
        local = local[selected]
        counts = tuple(torch.bincount(local[local >= 0], minlength=16).tolist())
        backend = _LocalBackend(selected)
        up = torch.randn(16, 16, 8, dtype=x.dtype, requires_grad=True)
        down = torch.randn(16, 8, 16, dtype=x.dtype, requires_grad=True)
        layer = _layer(backend, up, down)
        layer._single_stream = ordered
        inputs = (x, weights, up, down)
        outputs = []

        def block(hidden, gates):
            result = layer._received_compute_combine(
                hidden, gates, hidden[selected].detach(), local, gates[selected].detach(), len(x), counts, x.dtype
            )
            outputs.append(result.detach().clone())
            return result

        token = mode.set(retain)
        try:
            got = scoped_checkpoint_func(checkpoint)(block, x, weights, use_reentrant=reentrant)
            got.backward(dy)
        finally:
            mode.reset(token)
        tail = ["ordered return"] if ordered else ["return", "wait"]
        assert backend.events == ["combine", "reverse dispatch", *tail]
        plan = build_routing_sort_plan(local, 16, counts)
        sorted_inputs = MoEGatherPermute.apply(x[selected], plan.token_indices, plan.inv_map)
        pre = grouped_mm(sorted_inputs, up, offs=plan.offsets)
        out = grouped_mm(pre.relu().square(), down, offs=plan.offsets)
        scales = plan.permute_weights(weights[selected]).bfloat16()
        y = MoEWeightedUnpermute.apply(out, scales, plan.token_indices, plan.inv_map)
        expected = torch.zeros_like(x).index_copy_(0, selected, y)
        if reentrant:
            assert len(outputs) == 2
        for output in (got, *outputs):
            assert torch.equal(expected.view(torch.uint8), output.view(torch.uint8))
        for operand, reference in zip(inputs, torch.autograd.grad(expected, inputs, dy), strict=True):
            assert torch.equal(operand.grad.view(torch.uint8), reference.view(torch.uint8))
            operand.grad = None


@pytest.mark.parametrize(
    "shape,ordered", [((1, 1279), False), ((32, 1024), True), ((1, 32768), True), ((3, 3901), True)]
)
@pytest.mark.parametrize("backend", ["auto", "legacy", "elastic"])
def test_expert_schedule_before_first_dispatch(monkeypatch, shape, ordered, backend):
    monkeypatch.delenv("HALO_NEMOTRON_FP8", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    original = SimpleNamespace(buffer=None)
    new = SimpleNamespace(buffer=None)
    layer = _layer(original, torch.empty(16, 2688, 1856, device="meta"), torch.empty(16, 1856, 2688, device="meta"))
    layer.dispatcher.ep_config = SimpleNamespace(ep_buffer_backend=backend)
    layer.expert_tp_size = 1
    layer._local_ep = True

    def build(dispatch, requested):
        assert dispatch is layer.dispatcher and requested == "auto"
        return new

    monkeypatch.setattr("halo.distributed.expert_parallel.families.nemotron_h.build_ep_backend", build)
    NemotronCheckpointing(shape).on_train_begin(None, None, None, model=layer)
    assert layer._single_stream == ordered
    assert layer._local_ep != ordered
    assert layer.dispatcher.backend is (new if ordered and backend == "auto" else original)


@pytest.mark.parametrize("ordered", [False, True])
def test_empty_rank_joins_both_collectives(ordered):
    x = torch.ones(3, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.rand(3, 6, requires_grad=True)
    up = torch.randn(16, 16, 8, dtype=x.dtype, requires_grad=True)
    down = torch.randn(16, 8, 16, dtype=x.dtype, requires_grad=True)
    backend = _LocalBackend(torch.empty(0, dtype=torch.int64))
    layer = _layer(backend, up, down)
    layer._single_stream = ordered
    y = layer._received_compute_combine(x, w, x[:0], None, w[:0], 3, (0,) * 16, x.dtype)
    y.sum().backward()
    tail = ["ordered return"] if ordered else ["return", "wait"]
    assert backend.events == ["combine", "reverse dispatch", *tail]
    assert not x.grad.any() and not w.grad.any()
    assert up.grad is down.grad is None


def test_async_wait_survives_failure(monkeypatch):
    x = torch.randn(1, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.ones(1, 6)
    layer = _layer(
        _LocalBackend(torch.arange(1)), torch.randn(16, 16, 8).bfloat16(), torch.randn(16, 8, 16).bfloat16()
    )
    output = layer._received_compute_combine(x, w, x, torch.arange(6)[None, :], w, 1, (1,) * 6 + (0,) * 10, x.dtype)

    def fail(*args):
        raise RuntimeError("dW failure")

    monkeypatch.setattr(nemotron_backward, "grouped_mm_grads", fail)
    with pytest.raises(RuntimeError, match="dW failure"):
        output.sum().backward()
    assert layer.dispatcher.backend.events[-2:] == ["return", "wait"]


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("fail", [False, True])
def test_split_combine_and_deferred_up_gradient(monkeypatch, reentrant, fail):
    """CPU autograd orders the real combine, shared branch and expert replay on simulated streams."""
    backend = _LocalBackend(torch.arange(3))
    events = backend.events
    x = torch.randn(3, 16, dtype=torch.bfloat16, requires_grad=True)
    weights = torch.ones(3, 6, requires_grad=True)
    ids = torch.arange(6).repeat(3, 1)
    up = torch.randn(16, 16, 8, dtype=x.dtype, requires_grad=True)
    down = torch.randn(16, 8, 16, dtype=x.dtype, requires_grad=True)
    layer = _layer(backend, up, down)
    layer.dispatcher = dispatcher.DeepEPDispatcher.__new__(dispatcher.DeepEPDispatcher)
    layer.dispatcher._noop = layer.dispatcher._live = False
    layer.dispatcher.backend = backend
    layer._overlap_tokens = len(x)
    layer._single_stream = True
    layer.fc1_latent_proj = layer.fc2_latent_proj = torch.nn.Identity()
    layer._plain_shared_expert = lambda: True
    layer._perf = lambda _: nullcontext()
    layer._prepare_dispatch = lambda a, i, w, dtype: (a, w, (a.detach(), i, w.detach(), len(a), (3,) * 6 + (0,) * 10))
    current = SimpleNamespace(wait_stream=lambda _: events.append("join"))
    side = SimpleNamespace(wait_stream=lambda _: events.append("fork"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: current)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr("halo.distributed.expert_parallel.families.nemotron_h._shared_stream", lambda _: side)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: events.append("input" if s is side else "output"))
    grads = nemotron_backward.grouped_mm_grads

    def gradient(a, w, *args):
        events.append("up" if w.shape == up.shape else "down")
        if fail and w.shape == up.shape:
            raise RuntimeError("up gradient failed")
        return grads(a, w, *args)

    def block(a, w):
        def shared():
            result = a.square()
            if result.requires_grad:
                result.register_hook(lambda _: events.append("shared gradient"))
            return result

        return layer._dispatch_compute_combine_shared(a, ids, w, a.dtype, a.shape, shared)

    monkeypatch.setattr(nemotron_backward, "grouped_mm_grads", gradient)
    token = mode.set(2)
    try:
        y = scoped_checkpoint_func(checkpoint)(block, x, weights, use_reentrant=reentrant)
        with pytest.raises(RuntimeError, match="up gradient failed") if fail else nullcontext():
            y.sum().backward()
    finally:
        mode.reset(token)
    assert events[:5] == ["fork", "input", "combine", "join", "output"]
    assert events.count("fork") == events.count("join") == 2
    assert events.count("combine") == 1
    assert events.index("reverse dispatch") < events.index("shared gradient") < events.index("down")
    assert events[-4:] == ["down", "return", "up", "wait"]


def test_overlap_reservation_and_eviction(monkeypatch):
    layer = torch.nn.Module()
    layer.block_type = "moe"
    layer.config = SimpleNamespace(hidden_size=2688, num_experts_per_tok=6, moe_intermediate_size=1856)
    mixer = _layer(None, torch.empty(16, 2688, 1856, device="meta"), torch.empty(16, 1856, 2688, device="meta"))
    mixer.fc1_latent_proj = mixer.fc2_latent_proj = torch.nn.Identity()
    mixer._plain_shared_expert = lambda: True
    mixer._single_stream = True
    layer.mixer = mixer
    policy = NemotronCheckpointing((1, 8192))
    policy.steps = 2
    policy.original[layer] = lambda fn, x: fn(x)
    policy.samples[0] = (0, SimpleNamespace(elapsed_time=lambda _: 1), None, {})
    memory = nemotron_checkpointing.Memory(80 << 30, 80 << 30)
    peak = 64 << 30
    monkeypatch.setattr(nemotron_checkpointing, "memory_snapshot", lambda: memory)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    policy.on_step_end(None, None, None)
    charge = overlap_workspace(mixer, 8192)
    assert charge > 2 * 8192 * 6 * (2688 + 1856) * 2
    assert memory.ceiling == 76 << 30
    assert policy.budget == memory.ceiling - peak - charge
    assert mixer._overlap_tokens == 8192
    policy.steps = 3
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: memory.ceiling)
    policy.on_step_end(None, None, None)
    assert not policy.budget and not mixer._overlap_tokens
    policy.on_train_end(None, None, None)


def test_weight_cache_budget(monkeypatch):
    ep8_fp8.clear_weight_cache()
    w = torch.nn.Parameter(torch.ones((1, 256, 128), dtype=torch.bfloat16))
    pair_bytes = w.numel() + 2 * 4
    calls = []

    class Pack:
        def __getitem__(self, grid):
            def pack(mat, data, sf, data_t, sf_t, *args, **kwargs):
                calls.append(data_t is not None)

            return pack

    monkeypatch.setattr(ep8_fp8, "_pack_weight", Pack())
    for capacity in (0, 1, 2):
        monkeypatch.setattr(ep8_fp8, "weight_cache_limit", lambda: capacity * pair_bytes)
        first = ep8_fp8._weight_operand(w, False, "deep_gemm")
        assert calls[-1] is (capacity == 2)
        assert ep8_fp8.weight_cache_bytes() == capacity * pair_bytes
        assert (ep8_fp8._weight_operand(w, False, "deep_gemm") is first) is bool(capacity)
        ep8_fp8._weight_operand(w, True, "deep_gemm")
        with torch.no_grad():
            w.add_(1)
        assert ep8_fp8._weight_operand(w, False, "deep_gemm") is not first
        assert ep8_fp8.weight_cache_bytes() == capacity * pair_bytes
        ep8_fp8.clear_weight_cache()


def test_two_stream_schedule(monkeypatch):
    """Observe both dependency edges, the final join and lifetime recording without a CUDA runtime."""
    backend = _LocalBackend(torch.arange(2))
    events = backend.events

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            events.append(f"{self.name} waits {other.name}")

    class DeviceTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    current, side = Stream("main"), Stream("side")
    records = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: current)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(nemotron_backward, "_weight_stream", lambda _: side)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, stream: records.append((t, stream)))

    def gradient(x, dy, ends, live, *, scales, rows, relu2):
        events.append("down dW" if relu2 else "up dW")
        return torch.empty(16, x.size(1), dy.size(1), dtype=torch.bfloat16)

    def project(x, w, *args):
        events.append("down dX" if w.size(1) == 8 else "up dX")
        return torch.zeros(x.size(0), w.size(1), dtype=torch.bfloat16)

    monkeypatch.setattr(nemotron_backward, "ragged_dw", gradient)
    monkeypatch.setattr(nemotron_backward, "_project", project)
    dy = torch.ones(2, 16, dtype=torch.bfloat16)
    up = torch.empty(16, 16, 8, dtype=dy.dtype)
    down = torch.empty(16, 8, 16, dtype=dy.dtype)
    rows, slots = torch.arange(2), torch.tensor([0, 6], dtype=torch.int32)
    ends = torch.full((16,), 2, dtype=torch.int32)
    pre = torch.ones(2, 8, dtype=dy.dtype)
    inv = torch.tensor([[0], [1]])
    saved = (dy, torch.ones(2).bfloat16(), pre, dy, up, down, ends, rows, slots, inv, None, None, ends)
    ctx = SimpleNamespace(
        saved_tensors=saved,
        cacheable=False,
        fp8=False,
        wire=False,
        active=True,
        single_stream=False,
        local_only=False,
        defer_up=False,
        weights_shape=(2, 6),
        backend=backend,
        handle=2,
        routing_dtype=torch.float32,
        maybe_clear_saved_tensors=lambda: None,
    )
    monkeypatch.setattr(
        nemotron_backward, "scatter_grads", lambda *args: (dy.as_subclass(DeviceTensor), torch.ones(2, 6))
    )
    nemotron_backward.NemotronReplay.backward(ctx, dy)
    assert events == [
        "reverse dispatch",
        "side waits main",
        "down dW",
        "down dX",
        "side waits main",
        "up dW",
        "up dX",
        "return",
        "wait",
        "main waits side",
    ]
    assert sum(stream is current for _, stream in records) == 2
    assert {id(t) for t, stream in records if stream is side} >= {id(pre), id(dy), id(ends)}


def test_replay_keeps_fp8_packet_and_handle(monkeypatch):
    monkeypatch.setenv("HALO_NEMOTRON_FP8", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8_DISPATCH", "1")
    monkeypatch.delenv("HALO_NEMOTRON_FP8_BACKEND", raising=False)
    calls = []
    x = torch.zeros(3, 2688, dtype=torch.bfloat16)
    ids = torch.zeros(3, 6, dtype=torch.long)
    weights = torch.ones(3, 6)
    packet = (torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.ones(3, 21))
    handle = object()

    def dispatch(operand, idx, gates):
        calls.append("dispatch")
        assert operand is packet
        return operand, idx, gates, handle, (128,) * 16

    d = SimpleNamespace(
        backend=SimpleNamespace(dispatch_forward=dispatch),
        _ensure_buffer=lambda *args: calls.append("ensure"),
    )
    monkeypatch.setattr(dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.long))
    monkeypatch.setattr(dispatcher, "pack_dispatch", lambda x, width: packet)
    owner = object()
    scope = RecomputeScope()
    with scope:
        original = dispatcher.DeepEPDispatcher.dispatch_fp8(d, x, ids, weights, owner)
    with scope:
        replay = dispatcher.DeepEPDispatcher.dispatch_fp8(d, x, ids, weights, owner)
    assert calls == ["ensure", "dispatch"]
    assert replay[0] is original[0] and replay[1] is None
    assert replay[2] is original[2] and replay[3] is handle


def test_dispatch_eligibility_is_independent_of_local_tokens(monkeypatch):
    class DeviceTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    torch.nn.Module.__init__(layer)
    layer.ep_size, layer.num_experts, layer.top_k, layer.expert_tp_size = 8, 128, 6, 1
    layer.dispatcher = SimpleNamespace(_noop=False)
    layer._use_grouped_mm = True
    layer._lowp = None
    layer._expert_lora_attrs = frozenset()
    layer.act_fn = type("ReLUSquaredActivation", (), {})()
    layer.up_proj = torch.empty((16, 2688, 1856), device="meta", dtype=torch.bfloat16, requires_grad=True)
    layer.down_proj = torch.empty((16, 1856, 2688), device="meta", dtype=torch.bfloat16, requires_grad=True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setenv("HALO_NEMOTRON_EP_DW_OVERLAP", "1")
    with RecomputeScope():
        for n in (0, 1, 1024, 4096):
            x = torch.empty(n, 2688, device="meta", dtype=torch.bfloat16).as_subclass(DeviceTensor)
            assert layer._uses_expert_replay(x, x.dtype)
        for attr, value in (
            ("ep_size", 4),
            ("num_experts", 512),
            ("expert_tp_size", 2),
            ("_expert_lora_attrs", {"up_proj"}),
            ("_lowp", SimpleNamespace(enabled=True)),
            ("_use_grouped_mm", False),
            ("training", False),
        ):
            with monkeypatch.context() as m:
                m.setattr(layer, attr, value)
                assert not layer._uses_expert_replay(x, x.dtype)
        monkeypatch.setenv("HALO_NEMOTRON_EP_DW_OVERLAP", "0")
        assert not layer._uses_expert_replay(x, x.dtype)


@pytest.mark.parametrize(
    "request_gemm,request_wire,admitted,gemm,wire",
    [
        (None, None, False, False, False),
        (None, None, True, False, False),
        (None, "1", True, False, False),
        ("0", "1", True, False, False),
        ("1", "1", False, False, False),
        ("1", None, True, True, False),
        ("1", "1", True, True, True),
    ],
)
def test_replay_precision_controls(monkeypatch, request_gemm, request_wire, admitted, gemm, wire):
    """Check the actual dispatch and projection choices, including a stale admission flag."""
    for key, value in (("HALO_NEMOTRON_FP8", request_gemm), ("HALO_NEMOTRON_FP8_DISPATCH", request_wire)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    monkeypatch.delenv("HALO_NEMOTRON_FP8_BACKEND", raising=False)
    x = torch.zeros(2048, 16, dtype=torch.bfloat16)
    ids = torch.zeros(len(x), 6, dtype=torch.long)
    weights = torch.ones_like(ids, dtype=torch.float32)
    layer = _layer(None, torch.empty(16, 16, 8), torch.empty(16, 8, 16))
    layer._fp8_admitted = admitted
    layer.dispatcher.dispatch = lambda *a, **kw: x
    layer.dispatcher.dispatch_fp8 = lambda *a: (x, weights)
    events = []
    module = "halo.distributed.expert_parallel.families.nemotron_h"
    monkeypatch.setattr(module + ".warm_expert_backward", lambda *args: events.append(args[-1]))
    monkeypatch.setattr(module + ".warm_dispatch", lambda *args: events.append("pack"))
    recv = layer._dispatch_tokens(x, ids, weights, x.dtype)
    assert isinstance(recv, tuple) is wire
    assert events == ([True, "pack"] if wire else [False])

    def capture(hidden, routing, up, down, packet, backend, handle):
        return packet[4]

    monkeypatch.setattr(nemotron_backward.NemotronReplay, "apply", capture)
    assert layer._received_compute_combine(x, weights, recv, ids, weights[:0], None, None, x.dtype) is gemm


def test_fp8_entry_points_require_consent(monkeypatch):
    monkeypatch.delenv("HALO_NEMOTRON_FP8", raising=False)
    monkeypatch.setenv("HALO_NEMOTRON_FP8_DISPATCH", "1")
    with pytest.raises(RuntimeError, match="FP8 projection requires"):
        ep8_fp8.projection(None, None, None)
    for master, dispatch in (("0", "1"), ("1", "0")):
        monkeypatch.setenv("HALO_NEMOTRON_FP8", master)
        monkeypatch.setenv("HALO_NEMOTRON_FP8_DISPATCH", dispatch)
        with pytest.raises(RuntimeError, match="Aligned projections require"):
            ep8_fp8.aligned_projection(None, None, None, False)
        with pytest.raises(RuntimeError, match="FP8 dispatch requires"):
            dispatcher.DeepEPDispatcher.dispatch_fp8(None, None, None, None, None)


def test_receive_plan_handles_nonlocal_slots_and_padded_stride(monkeypatch):
    torch.manual_seed(910)
    x = torch.randn(92, 64, dtype=torch.bfloat16)[:, :52]
    ids = torch.randint(-5, 16, (92, 6))
    ids[0] = -1
    counts = tuple(torch.bincount(ids[ids >= 0], minlength=16).tolist())
    ref = build_routing_sort_plan(ids, 16, counts)
    monkeypatch.setattr(nemotron_experts, "warmed", lambda *_: _HostModule())
    got, ordered = nemotron_experts.receive_plan(x, ids, 16, counts)
    for a, b in zip(got, ref, strict=True):
        assert torch.equal(a, b)
    assert torch.equal(ordered, x[ref.token_indices])

    class MismatchedCount(_HostModule):
        def launch(self, name, blocks, threads, args, *, cooperative=False):
            super().launch(name, blocks, threads, args, cooperative=cooperative)
            args[7][-1] = 0

    monkeypatch.setattr(nemotron_experts, "warmed", lambda *_: MismatchedCount())
    with pytest.raises(RuntimeError, match=nemotron_experts.RECEIVE_COUNTS_DISAGREE):
        nemotron_experts.receive_plan(x, ids, 16, counts)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
