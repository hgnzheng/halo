"""CPU checks for GPT-OSS expert overlap, checkpoint replay and the Hopper FP8 operand layout."""

from contextlib import nullcontext
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssConfig, GptOssTopKRouter

from halo.distributed.expert_parallel.deepep import backends, dispatcher
from halo.distributed.expert_parallel.families import gpt_oss_experts as experts
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels.fused_glu import ExpertBiasedGLU, GluCombine, _gptoss_launch
from halo.kernels.grouped_mm import segmented_product
from halo.kernels.lowp.routed_fp8 import Received, _cast_nt
from halo.kernels.moe_permute import _gather_reduce_kernel, _weighted_unpermute_bwd_kernel
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.ep_stubs import LoopbackBackend, bare_ep_layer
from tests.common.repo import probe_findings


@pytest.mark.parametrize("seed", range(5))
def test_bf16_dispatch_matches_ordered_top_four(seed):
    torch.manual_seed(seed)
    config = GptOssConfig(hidden_size=2880, num_local_experts=32, num_experts_per_tok=4)
    layer = bare_ep_layer(EPGptOssMoELayer)
    layer.router = GptOssTopKRouter(config).bfloat16()
    layer.fp32_router = False
    layer._forced_topk_indices = None
    x = torch.randn(1, 257, 2880, dtype=torch.bfloat16)
    with torch.no_grad():
        layer.router.weight.normal_(0, 0.02)
        layer.router.bias.normal_(0, 0.1)
        # Force ties at the selection boundary as well as ordinary random scores.
        layer.router.weight[:, 0].zero_()
        layer.router.bias[:6] = 1
        x[0, 0].zero_()
        logits = F.linear(x[0], layer.router.weight, layer.router.bias)
        values, expected = logits.topk(4, dim=-1)
        with patch.object(layer, "_dispatch_compute_combine", return_value=x[0]) as dispatch:
            layer(x)
        _, ids, weights, _ = dispatch.call_args.args
        assert torch.equal(ids, expected)
        assert torch.equal(weights, values.softmax(-1).float())


def _reconstructed_activation():
    torch.manual_seed(3)
    combine = GluCombine.gptoss(1.702, 7.0)
    pair = torch.randn(5, 2880, 2, dtype=torch.bfloat16)
    bg, bu = torch.randn(2, 4, 2880, dtype=torch.bfloat16)
    dy = torch.randn(5, 2880, dtype=torch.bfloat16)
    for dtype in (torch.int32, torch.int64):
        ids = torch.tensor([0, 0, 1, 1, 3], dtype=dtype)
        for dense in (True, False):
            g, u = (t.contiguous() if dense else t for t in pair.unbind(-1))
            g.requires_grad_()
            u.requires_grad_()
            y = ExpertBiasedGLU.apply(g, u, bg, bu, ids, combine)
            expected = torch.autograd.grad(y, (g, u), dy)
            dg, du, activation = experts._activation_backward(g, u, dy, combine, bg, bu, ids)
            assert dg.is_contiguous() and du.is_contiguous()
            assert torch.equal(y, activation)
            assert torch.equal(dg, expected[0]) and torch.equal(du, expected[1])


def _owner(log, wire):
    class Backend(LoopbackBackend):
        def dispatch_forward(self, x, topk_idx, topk_weights):
            rx, ids, rw, handle, counts = super().dispatch_forward(x, topk_idx, topk_weights)
            if wire:
                counts = Received(tuple((n + 127) // 128 * 128 for n in counts), rx, rw)
            return rx, ids, rw, handle, counts

        def dispatch_backward_async(self, dx, dr, handle):
            result = self.dispatch_backward(dx, dr, handle)
            return *result, SimpleNamespace(current_stream_wait=lambda: log.append(("wait", self._d, handle)))

    config = SimpleNamespace(dispatch_ep_group=None, ep_size=1, spans_domains=False)
    transport = dispatcher.DeepEPDispatcher(config, 4, 16)
    transport._noop = False
    transport.backend = Backend(transport, log)
    return SimpleNamespace(
        dispatcher=transport,
        _perf=nullcontext,
        _gptoss_glu=GluCombine.gptoss(1.702, 1.25),
        _fp8_moe=False,
        experts_per_rank=4,
        _require_recv_counts=lambda counts: counts,
        training=True,
    )


def _exercise(checkpointed, empty, wire=False):
    log = []
    owner = _owner(log, wire)

    def grouped(x, y, *, offs):
        segments = [slice(a, b) for a, b in pairwise([0, *offs.tolist()])]
        if y.ndim == 3:
            return torch.cat([x[rows] @ bank for rows, bank in zip(segments, y, strict=True)])
        log.append(("dw", None, None))
        return torch.stack([x[:, rows] @ y[rows] for rows in segments])

    def forward(x, ids, w, *params):
        return experts.GptOssExperts.apply(x, ids, w, *params, owner)

    ids = torch.tensor([[2, 1, -1, -1], [0, -1, -1, -1], [1, 0, 2, -1], [2, -1, -1, -1]])
    if empty:
        ids = torch.empty((0, 4), dtype=torch.long)
    gen = torch.Generator().manual_seed(11)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, requires_grad=True)

    x, w = rand(len(ids), 16), rand(*ids.shape)
    params = [rand(4, 16, 16) for _ in range(3)] + [rand(4, 16) for _ in range(3)]
    with (
        patch.object(dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(F, "grouped_mm", grouped),
    ):
        args = x, ids, w, *params
        if checkpointed is None:
            out = forward(*args)
        else:
            out = scoped_checkpoint_func(checkpoint)(forward, *args, use_reentrant=checkpointed)
        grad = rand(*out.shape).detach()
        out.backward(grad)

    expected_ops = ["dispatch_forward", "combine_forward", "combine_backward", "dispatch_backward"]
    assert [op for op, _, _ in log] == expected_ops + ([] if empty else ["dw"] * 3) + ["wait"]
    if empty:
        assert x.grad is not None and w.grad is not None
        assert all(p.grad is None for p in params)
        return
    gate, up, down, bg, bu, bd = params
    rows, slots = (ids >= 0).nonzero(as_tuple=True)
    e = ids[rows, slots]
    g = torch.einsum("nd,ndh->nh", x[rows], gate[e]) + bg[e]
    u = torch.einsum("nd,ndh->nh", x[rows], up[e]) + bu[e]
    y = torch.einsum("nh,nhd->nd", owner._gptoss_glu(g, u), down[e]) + bd[e]
    ref = torch.zeros_like(x).index_add(0, rows, y * w[rows, slots, None])
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    tensors = [x, w, *params]
    grads = torch.autograd.grad(ref, tensors, grad)
    torch.testing.assert_close(tuple(t.grad for t in tensors), grads, rtol=2e-5, atol=2e-5)


def _cast(pair):
    k, n = 192, 192
    kp = 256
    np = 384 if pair else 256
    gen = torch.Generator().manual_seed(15)
    w, up = [torch.randint(-8, 9, (2, k, n), generator=gen).float() for _ in range(2)]
    w[0].zero_()
    up[0].zero_()
    q = torch.empty(2, np, kp, dtype=torch.float8_e4m3fn)
    scales = torch.empty(2, np // 128, kp // 128)
    _cast_nt[(np // 128, kp // 128, 2)](w, up, q, scales, k, n, kp, np, pair)
    ref = torch.stack([w, up], -1).flatten(-2).mT if pair else w.mT
    ref = F.pad(ref, (0, kp - k, 0, np - ref.size(1)))
    ref_scales = ref.view(2, np // 128, 128, kp // 128, 128).abs().amax(dim=(2, 4)) / 448
    ref_scales.masked_fill_(ref_scales == 0, 1)
    torch.testing.assert_close(scales, ref_scales)
    scaled = ref / ref_scales.repeat_interleave(128, 1).repeat_interleave(128, 2)
    # The Triton interpreter rounds midpoint values (e.g. 168) away from zero, torch uses nearest-even.
    # Require exactly the nearest FP8 distance for every element, including padding.
    expected = scaled.to(q.dtype).float()
    torch.testing.assert_close((q.float() - scaled).abs(), (expected - scaled).abs(), atol=0, rtol=0)


def _down_bias():
    width, stride = 13, 16
    y = torch.arange(3 * stride).view(3, stride).float()[:, :width]
    bias = torch.arange(4 * width).view(4, width).float()
    groups = torch.tensor([0, 2, 3])
    weights = torch.tensor([0.25, 0.5, 0.75])
    idx = torch.tensor([0, 1, 0])
    inverse = torch.tensor([[0, 2, 3, 3], [1, 3, 3, 3]])
    output = torch.empty(2, width)
    _gather_reduce_kernel[(2, 1)](y, weights, inverse, output, 3, width, 4, True, 16, bias, groups, stride)
    biased = y + bias[groups]
    expected = torch.zeros_like(output).index_add(0, idx, biased * weights[:, None])
    torch.testing.assert_close(output, expected)
    dy, ds = torch.empty(3, width), torch.empty(3)
    _weighted_unpermute_bwd_kernel[(3,)](output, y, weights, idx, dy, ds, width, width, 1, 16, bias, groups, stride)
    torch.testing.assert_close(dy, expected[idx] * weights[:, None])
    torch.testing.assert_close(ds, (expected[idx] * biased).sum(-1))


def test_backward_replay_and_layout():
    script = """
import os
os.environ['TRITON_INTERPRET']='1'
from tests.cpu.parallelism.test_gpt_oss_experts import _exercise, _cast, _down_bias, _reconstructed_activation
_reconstructed_activation()
_down_bias()
for empty in (False, True):
    for mode in (None, True, False):
        _exercise(mode, empty)
_exercise(None, False, wire=True)
for pair in (True, False):
    _cast(pair)
print('EXPERT_CHECK:')
"""
    assert probe_findings(script, "EXPERT_CHECK:") == []


def _check_projection_replay(checkpointed, empty):
    def run(async_receive):
        transport = []
        owner = _owner(transport, False)
        events = []
        if async_receive:

            def receive(grad, handle):
                events.append("issue")
                recv = torch.full_like(grad, float("nan"))

                def wait():
                    recv.copy_(grad)
                    events.append("wait")

                return recv, SimpleNamespace(current_stream_wait=wait)

            owner.dispatcher.backend.combine_backward_async = receive

        project = experts._projections

        def projections(*args):
            events.append("project")
            return project(*args)

        gen = torch.Generator().manual_seed(37)

        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.bfloat16, requires_grad=True)

        ids = torch.tensor([[0, 2], [2, -1], [0, 1], [1, -1]])
        if empty:
            ids = ids[:0]
        x = rand(len(ids), 16)
        w = rand(*ids.shape).float().detach().requires_grad_()
        banks = rand(4, 16, 32), rand(4, 16, 16), rand(4, 32), rand(4, 16)

        def forward(x, w, gu, down, bg, bd):
            return experts.GptOssExperts.apply(x, ids, w, gu, None, down, bg, None, bd, owner)

        with (
            patch.object(dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64)),
            patch.object(experts, "grouped_product", segmented_product),
            patch.object(experts, "_projections", projections),
        ):
            args = x, w, *banks
            if checkpointed is None:
                out = forward(*args)
            else:
                out = scoped_checkpoint_func(checkpoint)(forward, *args, use_reentrant=checkpointed)
            out.backward(rand(*out.shape))
        if empty:
            assert [op for op, _, _ in transport] == [
                "dispatch_forward",
                "combine_forward",
                "combine_backward",
                "dispatch_backward",
                "wait",
            ]
        return events, (out, *(t.grad for t in args))

    _, expected = run(False)
    events, actual = run(True)
    if empty:
        assert events == []
    elif checkpointed is None:
        assert events == ["project"]
    else:
        assert events == ["project", "issue", "project", "wait"]
    for old, new in zip(expected, actual, strict=True):
        if old is None:
            assert new is None
        else:
            assert torch.equal(old, new)


def test_projection_replay_overlaps_receive():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.parallelism.test_gpt_oss_experts import _check_projection_replay
for checkpointed in (None, True, False):
    for empty in (True, False):
        _check_projection_replay(checkpointed, empty)
print("REPLAY_RECEIVE_OK:")
"""
    assert probe_findings(script, "REPLAY_RECEIVE_OK:") == []


@pytest.mark.parametrize("legacy", [True, False])
def test_async_transport_preserves_handle_and_gradient(legacy):
    handle, ack = object(), object()
    x, w = torch.randn(3, 7), torch.randn(3, 4)

    def combine(value, **options):
        assert options["handle"] is handle and options["topk_weights"] is w
        if legacy:
            assert options["previous_event"] == "ready" and options["async_finish"]
        else:
            assert options["async_with_compute_stream"]
        return value, w, ack

    buffer = SimpleNamespace(combine=combine, capture=lambda: "ready")
    backend = SimpleNamespace(buffer=buffer, _pad=lambda t: F.pad(t, (0, 1)), _slice=lambda t: t[:, :-1])
    variant = backends._LegacyBackend if legacy else backends._ElasticBackend
    dx, dr, done = variant.dispatch_backward_async(backend, x, w, handle)
    torch.testing.assert_close(dx, x)
    assert dr is w and done is ack


def _fused_interleaved_experts_uses_six_grouped_mm():
    log = []
    owner = _owner(log, False)
    calls = []

    def grouped(x, y, *, offs):
        segments = [slice(a, b) for a, b in pairwise([0, *offs.tolist()])]
        if y.ndim == 3:
            calls.append("act_or_dx")
            return torch.cat([x[rows] @ bank for rows, bank in zip(segments, y, strict=True)])
        calls.append("dw")
        return torch.stack([x[:, rows] @ y[rows] for rows in segments])

    ids = torch.tensor([[2, 1, -1, -1], [0, -1, -1, -1], [1, 0, 2, -1], [2, -1, -1, -1]])
    gen = torch.Generator().manual_seed(19)
    x = torch.randn(len(ids), 16, generator=gen, requires_grad=True)
    w = torch.randn(*ids.shape, generator=gen, requires_grad=True)
    gate_up = torch.randn(4, 16, 32, generator=gen, requires_grad=True)
    down = torch.randn(4, 16, 16, generator=gen, requires_grad=True)
    bgu = torch.randn(4, 32, generator=gen, requires_grad=True)
    bd = torch.randn(4, 16, generator=gen, requires_grad=True)
    with (
        patch.object(dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(F, "grouped_mm", grouped),
    ):
        out = experts.GptOssExperts.apply(x, ids, w, gate_up, None, down, bgu, None, bd, owner)
        grad = torch.randn(out.shape, generator=gen)
        grads = torch.autograd.grad(out, (x, w, gate_up, down, bgu, bd), grad)
    assert calls.count("dw") == 2 and len(calls) == 6
    rows, slots = (ids >= 0).nonzero(as_tuple=True)
    e = ids[rows, slots]
    gu = torch.einsum("nd,ndh->nh", x[rows], gate_up[e]) + bgu[e]
    y = torch.einsum("nh,nhd->nd", owner._gptoss_glu(gu[:, ::2], gu[:, 1::2]), down[e]) + bd[e]
    ref = torch.zeros_like(x).index_add(0, rows, y * w[rows, slots, None])
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(grads, torch.autograd.grad(ref, (x, w, gate_up, down, bgu, bd), grad), rtol=2e-5, atol=2e-5)


def test_fused_interleaved_experts_uses_six_grouped_mm():
    script = """
import os
os.environ['TRITON_INTERPRET']='1'
from tests.cpu.parallelism.test_gpt_oss_experts import _fused_interleaved_experts_uses_six_grouped_mm
_fused_interleaved_experts_uses_six_grouped_mm()
print('FUSED_INTERLEAVED_OK:')
"""
    assert probe_findings(script, "FUSED_INTERLEAVED_OK:") == []


def _inplace_activation_backward_parity():
    torch.manual_seed(17)
    combine = GluCombine.gptoss(1.702, 7.0)
    # Cover width > BLOCK (2880) and non-multiple tail (130), plus values outside +/-limit.
    for rows, width in ((5, 2880), (7, 130)):
        pair = (torch.randn(rows, width * 2, dtype=torch.bfloat16) * 6.0).contiguous()
        bg_packed = torch.randn(4, width * 2, dtype=torch.bfloat16)
        dy = torch.randn(rows, width, dtype=torch.bfloat16)
        for dtype in (torch.int32, torch.int64):
            ids = torch.arange(rows, dtype=dtype) % 4
            # Packed interleaved [g0, u0, g1, u1, ...]
            ref_dgu, ref_du, ref_act = experts._activation_backward(
                pair.clone(), None, dy.clone(), combine, bg_packed, None, ids, inplace=False
            )
            g_in = pair.clone()
            da_in = dy.clone()
            dgu, du, act = experts._activation_backward(
                g_in, None, da_in, combine, bg_packed, None, ids, inplace=True
            )
            assert du is None and ref_du is None
            assert dgu is g_in and act is da_in
            assert torch.equal(dgu, ref_dgu)
            assert torch.equal(act, ref_act)

            # Separate contiguous (g, u)
            g_sep = pair[:, ::2].contiguous()
            u_sep = pair[:, 1::2].contiguous()
            bg = bg_packed[:, ::2].contiguous()
            bu = bg_packed[:, 1::2].contiguous()
            ref_dg, ref_du, ref_act = experts._activation_backward(
                g_sep.clone(), u_sep.clone(), dy.clone(), combine, bg, bu, ids, inplace=False
            )
            g_in, u_in, da_in = g_sep.clone(), u_sep.clone(), dy.clone()
            dg, du, act = experts._activation_backward(g_in, u_in, da_in, combine, bg, bu, ids, inplace=True)
            assert dg is g_in and du is u_in and act is da_in
            assert torch.equal(dg, ref_dg) and torch.equal(du, ref_du) and torch.equal(act, ref_act)

            # Stride-2 interleaved views share storage: dg/du stay out-of-place, da still reuses in-place.
            shared = pair.clone()
            g_v, u_v = shared[:, ::2], shared[:, 1::2]
            da_in = dy.clone()
            dg_v, du_v, act_v = experts._activation_backward(g_v, u_v, da_in, combine, bg, bu, ids, inplace=True)
            assert dg_v is not g_v and du_v is not u_v and act_v is da_in
            assert torch.equal(shared, pair)
            assert torch.equal(dg_v, ref_dg) and torch.equal(du_v, ref_du) and torch.equal(act_v, ref_act)

    # Aliasing guard: non-contiguous grad cannot be overwritten in place as activation.
    g_small = torch.randn(4, 32, dtype=torch.bfloat16)
    bad_grad = torch.randn(16, 4, dtype=torch.bfloat16).t()
    with pytest.raises(ValueError, match="Cannot overwrite grad in place"):
        _gptoss_launch(g_small, None, combine, grad=bad_grad, activation=bad_grad, inplace=True)


def _retain_graph_preserves_saved_gate_up():
    log = []
    owner = _owner(log, False)
    gen = torch.Generator().manual_seed(29)
    ids = torch.tensor([[0, 2], [2, -1], [0, 1], [1, -1]])
    x = torch.randn(len(ids), 16, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(*ids.shape, generator=gen, dtype=torch.float32, requires_grad=True)
    gu = torch.randn(4, 16, 32, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    down = torch.randn(4, 16, 16, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    bg = torch.randn(4, 32, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    bd = torch.randn(4, 16, generator=gen, dtype=torch.bfloat16, requires_grad=True)
    with (
        patch.object(dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(experts, "grouped_product", segmented_product),
    ):
        out = experts.GptOssExperts.apply(x, ids, w, gu, None, down, bg, None, bd, owner)
        grad = torch.randn(out.shape, generator=gen, dtype=torch.bfloat16)
        first = torch.autograd.grad(out, (x, w, gu, down, bg, bd), grad, retain_graph=True)
        second = torch.autograd.grad(out, (x, w, gu, down, bg, bd), grad, retain_graph=False)
    for a, b in zip(first, second, strict=True):
        assert torch.equal(a, b)


def test_inplace_activation_backward_is_bit_exact_and_retain_graph_safe():
    script = """
import os
os.environ['TRITON_INTERPRET']='1'
from tests.cpu.parallelism.test_gpt_oss_experts import (
    _inplace_activation_backward_parity,
    _retain_graph_preserves_saved_gate_up,
)
_inplace_activation_backward_parity()
_retain_graph_preserves_saved_gate_up()
print('INPLACE_GLU_OK:')
"""
    assert probe_findings(script, "INPLACE_GLU_OK:") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
