"""Training policy, packet lifetimes, gradients and graph boundaries without a driver."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from halo.callbacks import nemotron_checkpointing
from halo.callbacks.nemotron_checkpointing import (
    ActivationBatch,
    NemotronCheckpointing,
    activation_budget,
    admit_fp8,
    select_graphs,
)
from halo.distributed.expert_parallel.families import nemotron_h
from halo.distributed.expert_parallel.families.nemotron_backward import NemotronReplay
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.moe_route_sort import aligned_plan, build_routing_sort_plan
from halo.kernels.nemotron_graph import (
    CHUNK,
    MAX_BLOCK_BYTES,
    BlockGraph,
    active_block,
    graph_charge,
    scan_shape,
    small_shape,
)
from halo.kernels.nemotron_latency import (
    CAPACITY,
    MIN_QUEUE_DEPTH,
    TRANSPORT_BYTES,
    LowLatencyExperts,
    low_latency_experts,
)
from halo.model_loading.liger.supervised_rows import shifted_targets
from halo.models import nemotron_sac
from halo.models.mem_budget_planner import choose_modes, hybrid_modes
from halo.models.nemotron_sac import install_projection, mode, operator_checkpoint

GIB = 1 << 30
LENGTHS = (768, 1024, 1536, 2048, 3072, 4096, 5120, 6144)


def test_defaults_and_fp8_consent(monkeypatch):
    for name in rank_uniform_settings():
        if name.startswith("HALO_NEMOTRON"):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("HALO_CUDA_NVRTC", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_NVRTC", raising=False)
    flags = rank_uniform_settings()
    assert flags["HALO_CUDA_NVRTC"] == "auto"
    assert flags["HALO_NEMOTRON_SSD"] == "wave3"
    monkeypatch.setenv("HALO_NEMOTRON_NVRTC", "1")
    monkeypatch.setenv("HALO_CUDA_NVRTC", "0")
    assert rank_uniform_settings()["HALO_CUDA_NVRTC"] == "0"
    assert not flags["HALO_NEMOTRON_FP8"] and not flags["HALO_NEMOTRON_FP8_DISPATCH"]
    assert flags["HALO_NEMOTRON_SAC"] == "operator"
    assert flags["HALO_NEMOTRON_GRAPH"] == "ssd"
    assert flags["HALO_NEMOTRON_SSD_PRECISION"] == "compensated_bf16"
    monkeypatch.setenv("HALO_NEMOTRON_GRAPH", "blocks")
    assert rank_uniform_settings()["HALO_NEMOTRON_GRAPH"] == "blocks"
    monkeypatch.setenv("HALO_NEMOTRON_SSD_PRECISION", "ieee")
    assert rank_uniform_settings()["HALO_NEMOTRON_SSD_PRECISION"] == "ieee"
    monkeypatch.delenv("HALO_NEMOTRON_GRAPH", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SSD_PRECISION", raising=False)
    for suffix in ("ADAPTIVE_GC", "TILED_SSD", "FUSED_MAMBA", "FUSED_ROUTER", "EP_DW_OVERLAP", "FLCE", "RAGGED_DW"):
        assert flags["HALO_NEMOTRON_" + suffix]
    monkeypatch.setenv("HALO_NEMOTRON_FP8", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8_DISPATCH", "1")
    assert rank_uniform_settings()["HALO_NEMOTRON_FP8"]
    assert rank_uniform_settings()["HALO_NEMOTRON_FP8_DISPATCH"]


@pytest.mark.parametrize("shape", [(1, 8192), (1, 16384), (1, 32768), (8, 4096), (4, 32768)])
def test_large_shapes_keep_scoped_checkpointing(shape):
    policy = NemotronCheckpointing(shape)
    for _ in range(4):
        policy.on_step_begin(None, None, None)
        policy.on_step_end(None, None, None)
    assert policy.steps == 0 and not policy.graphs and not policy.original
    assert not small_shape(shape) and not admit_fp8(shape, 79 * GIB, 80 * GIB, 11 * GIB)


@pytest.mark.parametrize("length", LENGTHS)
def test_post_adam_limits(length):
    shape = (1, length)
    assert small_shape(shape) and admit_fp8(shape, 59 * GIB, 80 * GIB, 11 * GIB)
    assert admit_fp8(shape, 48 * GIB, 80 * GIB, 11 * GIB)
    assert not admit_fp8(shape, 48 * GIB - 1, 80 * GIB, 11 * GIB)
    assert activation_budget(80 * GIB, 40 * GIB, 38 * GIB, 68 * GIB) == 6 * GIB
    assert activation_budget(80 * GIB, 4 * GIB, 20 * GIB, 20 * GIB, 3 * GIB) == 0
    assert activation_budget(80 * GIB, 40 * GIB, 39 * GIB, 36 * GIB) == 39 * GIB
    graph = BlockGraph(shape)
    assert graph.run(torch.neg, (torch.zeros(1, length),)) is None
    assert graph.ready
    assert graph_charge("mamba", length) == (176 << 20) + length * (200 << 10)
    assert small_shape((2, length // 2))
    assert hybrid_modes(shape, ["expert"], [[(1, 0, 1), (3, GIB, 5)]], GIB) == (3,)


def test_post_adam_budget_tracks_physical_memory():
    # External allocations reduce the budget even when the allocator can reuse all cached blocks.
    for total in (60 * GIB, 80 * GIB, 160 * GIB):
        reserve = min(total // 20, 4 * GIB)
        base = total - reserve
        used = 32 * GIB
        assert activation_budget(total, total - used, used, used) == base - used
        free = total - used - total // 20
        assert activation_budget(total, free, used, used, GIB) == base - used - total // 20


def test_graph_admission_follows_chunk_and_byte_limits():
    for shape in ((), (1,), (1, 128, 1), (0, 128), (1, 0), (1, -128), (1, None), (True, 128)):
        assert not small_shape(shape)
    for batch in range(1, 9):
        for length in range(1, 8193):
            fits = graph_charge("mamba", batch * length) <= MAX_BLOCK_BYTES
            assert small_shape((batch, length)) == (fits and length % CHUNK == 0)


@pytest.mark.parametrize("shape", [(1, n) for n in LENGTHS] + [(3, 896)])
def test_retained_expert_admission(monkeypatch, shape):
    monkeypatch.setenv("HALO_NEMOTRON_GRAPH", "blocks")
    monkeypatch.setenv("HALO_NEMOTRON_LOW_LATENCY", "1")
    monkeypatch.setenv("HALO_NEMOTRON_FP8", "0")
    monkeypatch.setenv("HALO_NEMOTRON_MEM_BUDGET", "0")
    monkeypatch.setattr(nemotron_checkpointing, "rank_min", lambda x: x)
    monkeypatch.setattr(nemotron_checkpointing, "rank_max", lambda x: x)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (40 * GIB, 80 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 39 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_stats", dict)
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda: 1)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    layer = torch.nn.Module()
    layer.block_type = "moe"
    layer.mixer = SimpleNamespace()
    layer.config = SimpleNamespace(hidden_size=2688, num_experts_per_tok=6, moe_intermediate_size=1856)
    for depth, peak, enabled in (
        (MIN_QUEUE_DEPTH, 36, True),
        (MIN_QUEUE_DEPTH - 1, 36, False),
        (MIN_QUEUE_DEPTH, 64, False),
    ):
        monkeypatch.setenv("NVSHMEM_QP_DEPTH", str(depth))
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda peak=peak: peak * GIB)
        policy = NemotronCheckpointing(shape)
        policy.hopper = policy.native = True
        policy.on_step_begin(None, None, None)
        try:
            assert scan_shape(shape)
            policy.original[layer] = lambda fn, x: fn(x)
            start = SimpleNamespace(elapsed_time=lambda end: 1)
            policy.samples[0] = (0, start, None, {})
            policy.steps = 2
            policy.on_step_end(None, None, None)
            assert policy.latency is enabled
            assert policy.budget == (75 - peak) * GIB - (TRANSPORT_BYTES if enabled else 0)
            assert policy.graphs[0].shape == shape
            assert layer.mixer._latency_tokens == (math.prod(shape) if enabled else 0)
        finally:
            policy.on_train_end(None, None, None)
        assert layer.mixer._latency_tokens == 0


@pytest.mark.parametrize("complete", [False, True])
def test_long_sequence_state_budget(monkeypatch, complete):
    shape = (1, 32768)
    policy = NemotronCheckpointing(shape)
    caps = SimpleNamespace(portable=True, hopper=False, native_ep=True)
    monkeypatch.setattr(nemotron_checkpointing, "device_caps", lambda: caps)
    monkeypatch.setattr(
        nemotron_checkpointing, "memory_snapshot", lambda: nemotron_checkpointing.Memory(80 * GIB, 80 * GIB)
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 74 * GIB)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    policy.on_train_begin(None, None, None)
    assert policy.profile and not small_shape(shape)
    layer = torch.nn.Module()
    layer.block_type = "mamba"
    layer.config = SimpleNamespace(hidden_size=2688)
    layer.mixer = SimpleNamespace(
        in_proj=SimpleNamespace(out_features=10304),
        out_proj=SimpleNamespace(in_features=4096),
        num_heads=64,
        head_dim=64,
        ssm_state_size=128,
    )
    policy.original[layer] = lambda fn, x: fn(x)
    if complete:
        event = SimpleNamespace(elapsed_time=lambda end: end)
        policy.samples[0] = (2 * GIB, event, 1, {"state": [(event, 0.25)]})
    policy.steps = 2
    policy.on_step_end(None, None, None)
    assert policy.modes == ((3,) if complete else (0,))
    assert not policy.graphs
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 76 * GIB)
    policy.steps = 3
    policy.on_step_end(None, None, None)
    assert policy.modes == (0,) and policy.budget == 0
    policy.on_train_end(None, None, None)


def test_one_batch_veto_controls_every_block(monkeypatch):
    first, second = object(), object()
    batch = ActivationBatch(first, (2, 128))
    calls = []

    def minimum(values):
        calls.append(values)
        return [0] if len(calls) == 1 else values

    monkeypatch.setattr(nemotron_checkpointing, "rank_min", minimum)
    for shape, expected in (((2, 128), False), ((1, 256), True), ((3, 80), False), ((2, 129), False)):
        hidden = torch.zeros(*shape, 1)
        assert batch.allows(first, hidden) is expected
        assert batch.allows(second, hidden) is expected
    assert calls == [[1], [1], [0], [0]]


def test_scan_admission_uses_training_shape():
    assert not scan_shape((1, 2048))
    policy = NemotronCheckpointing((2, 1024))
    policy.on_step_begin(None, None, None)
    assert scan_shape((2, 1024))
    assert not scan_shape((1, 2048))
    policy.on_train_end(None, None, None)
    policy = NemotronCheckpointing((1, 4096))
    policy.on_step_begin(None, None, None)
    assert scan_shape(torch.Size((1, 4096)))
    assert not scan_shape(torch.Size((1, 2048)))
    policy.on_train_end(None, None, None)
    assert not scan_shape((1, 4096))


def test_joint_retention_budget():
    opts = [[(0, 0, 0), (4, 17, 11)], [(1, 0, 0), (2, 6, 5), (4, 13, 8)]]
    assert choose_modes(opts, 0, 1) == (0, 1)
    assert choose_modes(opts, 23, 1) == (4, 2)
    assert choose_modes(opts, 30, 1) == (4, 4)
    limit = 30 + graph_charge("expert", 1024)
    assert select_graphs(["mamba", "expert"], [4, 4], opts, limit, 1024) == ((4, 4), [1])
    assert select_graphs(["mamba", "expert"], [4, 4], opts, 30, 1024) == ((4, 4), [])


def test_graph_plan_charges_partial_layer_upgrade():
    kinds = ["mamba", "mamba", "attention", "expert"]
    modes = (4, 4, 2, 1)
    opts = [[(1, 0, 1), (2, 7, 4), (4, 13, 10)]] * 4
    budget = sum(graph_charge(k, 4096) for k in set(kinds)) + 4 * 13
    assert select_graphs(kinds, modes, opts, budget, 4096) == ((4, 4, 4, 4), [0, 2, 3])
    assert select_graphs(kinds, modes, opts, budget - 1, 4096) == ((4, 4, 4, 1), [0, 2])


def test_attention_stages_live_weights_and_releases_results():
    projections = tuple(torch.nn.Linear(5, n, bias=False) for n in (4, 2, 2))
    layer = SimpleNamespace()
    calls = []

    def run(fn, inputs):
        calls.append(inputs[1]._version)
        return fn(*inputs)

    graph = SimpleNamespace(run=run, pending=None)
    for index, proj in enumerate(projections):
        install_projection(proj, projections, index)
    checkpoint = operator_checkpoint(
        lambda *_: pytest.fail("unexpected replay"), layer, "attention", 4, ActivationBatch(layer, (1, 3)), graph
    )
    x = torch.randn(1, 3, 5, requires_grad=True)
    for _ in range(2):
        with torch.no_grad():
            projections[0].weight.add_(0.5)
        result = checkpoint(lambda t: torch.cat([p(t) for p in projections], -1), x)
        torch.testing.assert_close(result, F.linear(x, torch.cat([p.weight for p in projections])))
        result.sum().backward()
        assert graph.pending is None and active_block.get() is None and mode.get() == 0
    assert calls[1] > calls[0]
    assert all(p.weight.grad is not None for p in projections)


def test_completion_shift_stays_inside_row():
    labels = torch.tensor([[1, 2, 3], [4, -100, 6]])
    assert shifted_targets(labels, None).tolist() == [[2, 3, -100], [-100, 6, -100]]
    assert shifted_targets(None, labels) is labels


def test_fp8_alignment_zeros_dummy_routes():
    experts = torch.tensor([[2, 0], [2, -1]])
    gates = torch.tensor([[0.3, 0.7], [0.4, 0.0]])
    plan = aligned_plan(experts, (1, 0, 2))
    assert plan.offsets.tolist() == [128, 128, 256]
    padded = plan.permute_weights(gates)
    assert padded.nonzero().flatten().tolist() == [0, 128, 129]
    torch.testing.assert_close(padded[[0, 128, 129]], gates.flatten()[[1, 0, 2]])


def _grouped(a, w, *, offs):
    result = []
    start = 0
    for i, stop in enumerate(offs.tolist()):
        result.append(a[start:stop] @ w[i] if w.ndim == 3 else a[:, start:stop] @ w[start:stop])
        start = stop
    return torch.cat(result) if w.ndim == 3 else torch.stack(result)


class _Transport:
    supports_async_dispatch_backward = True

    def __init__(self):
        self.dispatches = 0
        self.waits = 0

    def current_stream_wait(self):
        self.waits += 1

    def low_latency_dispatch(self, packet, experts, capacity, count, use_fp8):
        self.dispatches += 1
        assert not use_fp8
        assert len(packet) <= capacity == CAPACITY
        recv = packet.new_empty((3, capacity, packet.size(1)))
        ids = []
        for e in range(3):
            rows = (experts == e).any(1).nonzero().flatten()
            ids.append(rows if self.dispatches == 1 else rows.flip(0))
            recv[e, : len(rows)] = packet[ids[-1]]
        return recv, torch.tensor(list(map(len, ids))), ids, None, None

    def low_latency_combine(self, packet, experts, weights, handle, async_finish=False):
        assert weights.eq(1).all()
        result = packet.new_zeros((len(experts), packet.size(-1)))
        for e, rows in enumerate(handle):
            result[rows] += packet[e, : len(rows)]
        return result, self, None

    def combine_forward(self, x, weights, handle):
        return x

    def combine_backward(self, grad, handle):
        return grad

    def dispatch_backward_async(self, dx, dw, handle):
        return dx, dw, self


@pytest.mark.parametrize("length", LENGTHS)
def test_transport_rounds_and_bf16_parity(monkeypatch, length):
    monkeypatch.setattr(F, "grouped_mm", _grouped)
    # Exact binary fractions and paired gradients isolate packet order and lost rows from rounding.
    x = (torch.arange(length) // 2 % 3).view(-1, 1).bfloat16().requires_grad_()
    up = torch.tensor([1, 0, 2], dtype=x.dtype).view(3, 1, 1).requires_grad_()
    down = torch.ones_like(up, requires_grad=True)
    experts = torch.tensor([[0, 2]]).repeat(length, 1)
    weights = torch.tensor([[0.25, 0.5]]).repeat(length, 1).requires_grad_()
    backend = _Transport()
    y = low_latency_experts(x, experts, weights, up, down, backend, 0, length)
    ref = sum((x @ up[e]).relu().square() @ down[e] * weights[:, j : j + 1].bfloat16() for j, e in enumerate((0, 2)))
    assert y.dtype == torch.bfloat16 and torch.equal(y, ref)
    dy = x.new_tensor([[1], [-1]]).repeat(length // 2, 1)
    dy[2::CAPACITY] += 1
    inputs = x, weights, up, down
    torch.testing.assert_close(
        torch.autograd.grad(y, inputs, dy), torch.autograd.grad(ref, inputs, dy), atol=0, rtol=0
    )
    assert backend.dispatches == 2 * math.ceil(length / CAPACITY)
    assert backend.waits == math.ceil(length / CAPACITY)


def test_latency_uses_agreed_capacity_and_counts_routes_once(monkeypatch):
    cls = nemotron_h.EPNemotronHMoELayer
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.ep_size, layer.num_experts, layer.top_k, layer.expert_tp_size = 8, 128, 6, 1
    layer.fc1_latent_proj = layer.fc2_latent_proj = torch.nn.Identity()
    layer._expert_lora_attrs, layer._use_grouped_mm, layer._lowp = (), True, None
    layer.act_fn = type("ReLUSquaredActivation", (), {})()
    layer.up_proj = layer.down_proj = torch.empty(0, dtype=torch.bfloat16)
    layer._capture_routing, layer._captured_routing_chunks = True, []
    layer._latency_tokens = 3 * CAPACITY
    layer.dispatcher = SimpleNamespace(backend=SimpleNamespace(low_latency_buffer=object), dispatch_group=None)
    seen = []
    monkeypatch.setattr(layer, "_record_expert_load", seen.append)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda _: 0)
    monkeypatch.setattr(nemotron_h, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.long))
    monkeypatch.setattr(nemotron_h, "low_latency_experts", lambda *args: args[-1])
    x = torch.empty(CAPACITY + 1, 2688, dtype=torch.bfloat16)
    ids = torch.arange(6).repeat(len(x), 1)
    token = mode.set(4)
    try:
        result = layer._dispatch_compute_combine(x, ids, torch.ones_like(ids).float(), x.dtype)
    finally:
        mode.reset(token)
    assert result == layer._latency_tokens
    assert len(seen) == 1 and seen[0] is ids
    assert len(layer._captured_routing_chunks) == 1 and torch.equal(layer._captured_routing_chunks[0], ids)


def test_short_local_batch_joins_every_transport_round(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _grouped)
    x = torch.ones(3, 1, dtype=torch.bfloat16, requires_grad=True)
    bank = x.new_ones((3, 1, 1), requires_grad=True)
    ids = torch.zeros(3, 1, dtype=torch.long)
    weights = torch.ones(3, 1, requires_grad=True)
    backend = _Transport()
    y = low_latency_experts(x, ids, weights, bank, bank, backend, 0, 2 * CAPACITY + CHUNK)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.equal(x.grad, 2 * x) and torch.equal(weights.grad, weights)
    assert (backend.dispatches, backend.waits) == (6, 3)
    with pytest.raises(ValueError, match="token budget"):
        low_latency_experts(x, ids, weights, bank, bank, backend, 0, len(x) - 1)


@pytest.mark.parametrize("transport", ["low_latency", "grouped", "skew"])
def test_expert_gradient_and_packet_order(monkeypatch, transport):
    monkeypatch.setattr(F, "grouped_mm", _grouped)
    torch.manual_seed(73)
    experts = torch.tensor([[2, 0], [0, 2], [2, 0], [0, 2]])
    # Integer inputs keep the BF16 dot products and gate derivatives exactly representable.
    x, up, down = [torch.randint(-1, 2, shape).bfloat16().requires_grad_() for shape in ((4, 5), (3, 5, 3), (3, 3, 5))]
    weights = torch.tensor([[0.25, 0.5]] * 4, requires_grad=True)
    reference = torch.stack(
        [
            sum((row @ up[e]).relu().square() @ down[e] * gate[j] for j, e in enumerate(ids))
            for row, gate, ids in zip(x, weights, experts, strict=True)
        ]
    )
    backend = _Transport()
    if transport == "low_latency":
        out = LowLatencyExperts.apply(x, experts, weights, up, down, backend, 0)
    else:
        plan = build_routing_sort_plan(experts, 3, (4, 0, 4))
        packet = (x.detach(), weights.detach(), plan, None, False, False, {})
        if transport == "skew":
            # A local owner can receive many more tokens than it sent.
            source = torch.cat([x.detach()] * 3)
            incoming = weights.detach().repeat(3, 1)
            plan = build_routing_sort_plan(experts.repeat(3, 1), 3, (12, 0, 12))
            packet = (source, incoming, plan, None, False, False, {})
            backend.combine_forward = lambda y, *_: y[:4]
            backend.combine_backward = lambda dy, _: F.pad(dy, (0, 0, 0, 8))
            backend.dispatch_backward_async = lambda dx, dw, _: (dx[:4], dw[:4], backend)
        out = NemotronReplay.apply(x, weights, up, down, packet, backend, None)
    torch.testing.assert_close(out, reference, atol=0, rtol=0)
    inputs = (x, weights, up, down)
    grad = torch.randint(-1, 2, out.shape).to(out)
    torch.testing.assert_close(
        torch.autograd.grad(out, inputs, grad), torch.autograd.grad(reference, inputs, grad), atol=0, rtol=0
    )
    assert backend.waits == 1


def test_packed_attention_uses_live_boundaries(monkeypatch):
    projections = tuple(torch.nn.Linear(4, 128, bias=False) for _ in range(3))
    mixer = SimpleNamespace(
        training=True,
        is_causal=True,
        head_dim=128,
        scaling=0.125,
        attention_dropout=0.0,
        config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        o_proj=torch.nn.Linear(128, 4, bias=False),
        forward=lambda *a, **kw: ("eager", None),
    )
    nemotron_sac.install_attention(mixer, projections)

    def flash(q, k, v, qs, ks, mq, mk, **kw):
        assert kw["causal"] and mq == mk == 5
        assert torch.equal(qs, ks)
        return torch.cat([v[start:end].cumsum(0) for start, end in zip(qs[:-1], qs[1:], strict=True)])

    monkeypatch.setattr(nemotron_sac, "flash_kernel", lambda impl: flash)
    graph = SimpleNamespace(shape=(1, 5), run=lambda fn, args, constants: fn(*args, *constants))
    token = active_block.set(graph)
    try:
        x = torch.ones(1, 5, 4)
        assert mixer.forward(x) == ("eager", None)
        out = []
        for split in (2, 3):
            cu = torch.tensor([0, split, 5], dtype=torch.int32)
            info = {"cu_seq_lens_q": cu, "cu_seq_lens_k": cu}
            assert mixer.forward(x, attention_mask=x, **info) == ("eager", None)
            out.append(mixer.forward(x, **info)[0])
        assert not torch.equal(out[0], out[1])
        torch.testing.assert_close(out[0][:, 2], out[1][:, 3])
        graph.shape = (2, 5)
        offsets = torch.tensor([0, 2, 5, 7, 10], dtype=torch.int32)
        both, _ = mixer.forward(x.repeat(2, 1, 1), cu_seq_lens_q=offsets, cu_seq_lens_k=offsets)
        torch.testing.assert_close(both, out[0].repeat(2, 1, 1))
    finally:
        active_block.reset(token)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
