"""Bitwise parity for the cached combine used by the overlapped EP backward."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.deepep import dispatcher as deepep
from halo.distributed.expert_parallel.moe_layer import backward_overlap
from halo.kernels import fused_glu, moe_permute
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_route_sort import build_routing_sort_plan
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func


def _cpu_grouped_mm(a, b, *, offs):
    ends = offs.tolist()
    groups = list(zip([0, *ends[:-1]], ends, strict=True))
    if b.ndim == 3:
        return torch.cat([a[start:end] @ b[group] for group, (start, end) in enumerate(groups)])
    return torch.stack([a[:, start:end] @ b[start:end] for start, end in groups])


def _cpu_glu(gate, up, combine):
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


def _cpu_glu_backward(gate, up, grad_out, dgate, dup, combine):
    with torch.enable_grad():
        gate = gate.detach().float().requires_grad_()
        up = up.detach().float().requires_grad_()
        grad_gate, grad_up = torch.autograd.grad(_cpu_glu(gate, up, combine), (gate, up), grad_out.float())
    dgate.copy_(grad_gate)
    dup.copy_(grad_up)


@pytest.mark.parametrize("receive", ["mixed", "empty"])
@pytest.mark.parametrize("retain_expert_out", [False, True])
def test_skipping_replay_gather_matches_eager(monkeypatch, receive, retain_expert_out):
    monkeypatch.setattr(deepep, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(F, "grouped_mm", _cpu_grouped_mm)
    monkeypatch.setattr(fused_glu, "_glu_forward", _cpu_glu)
    monkeypatch.setattr(fused_glu, "_glu_backward", _cpu_glu_backward)
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", "160000000" if retain_expert_out else "1")
    ids = torch.tensor([[0, 1], [1, 3], [3, 3], [3, 0]])
    rows = torch.tensor([3, 1, 0] if receive == "mixed" else [], dtype=torch.long)
    recv_ids = ids[rows].masked_fill(ids[rows] >= 2, -1)
    counts = tuple(torch.bincount(recv_ids[recv_ids >= 0], minlength=2).tolist())
    plan = build_routing_sort_plan(recv_ids, 2, counts)
    gather_passes = []
    gather = moe_permute.gather_reduce_rows

    def record_gather(src, inv_map, weights=None):
        if weights is not None:
            scope = active_recompute_scope()
            gather_passes.append(scope.is_recompute if scope is not None else None)
        return gather(src, inv_map, weights)

    monkeypatch.setattr(moe_permute, "gather_reduce_rows", record_gather)
    monkeypatch.setattr(backward_overlap, "gather_reduce_rows", record_gather)

    def run(*, skip_gather):
        gather_passes.clear()
        dispatcher = deepep.DeepEPDispatcher(
            SimpleNamespace(dispatch_ep_group=None, ep_size=1, spans_domains=False), 2, 8
        )
        dispatcher._noop = False
        dispatcher._ensure_buffer = Mock()
        owner = torch.nn.Module()
        owner.dispatcher = dispatcher
        owner._fused_glu_mul = fused_glu.GluCombine.silu()
        handle = object()
        events, recomputed = [], []

        def restore(x):
            return x.new_zeros((len(ids), x.shape[1])).index_copy_(0, rows, x)

        def dispatch_forward(x, indices, weights):
            assert torch.equal(indices, ids)
            events.append("dispatch")
            return x[rows], recv_ids, weights[rows], handle, counts

        def combine_forward(x, weights, h):
            assert h is handle
            events.append("combine")
            return restore(x)

        def combine_backward(grad, h):
            assert h is handle
            events.append("reverse_dispatch")
            return grad[rows]

        def dispatch_backward(grad, weight_grad, h):
            assert h is handle
            if weight_grad is None:
                weight_grad = grad.new_empty((0, ids.shape[1]), dtype=torch.float32)
            return restore(grad), restore(weight_grad)

        def dispatch_backward_async(grad, weight_grad, h):
            events.append("reverse_combine_async")
            ready = dispatch_backward(grad, weight_grad, h)
            pending = tuple(torch.full_like(tensor, float("nan")) for tensor in ready)

            def wait():
                events.append("wait")
                for output, value in zip(pending, ready, strict=True):
                    output.copy_(value)

            return (*pending, SimpleNamespace(current_stream_wait=wait))

        dispatcher.backend = SimpleNamespace(
            dispatch_forward=dispatch_forward,
            combine_forward=combine_forward,
            combine_backward=combine_backward,
            dispatch_backward=dispatch_backward,
            dispatch_backward_async=dispatch_backward_async,
        )
        rng = torch.Generator().manual_seed(503)
        hidden, routing, gate_up, down = (
            torch.randn(shape, generator=rng, dtype=torch.bfloat16).requires_grad_()
            for shape in ((4, 8), (4, 2), (2, 8, 32), (2, 16, 8))
        )

        def forward(tokens, gates):
            received = dispatcher.dispatch(tokens, ids, gates, owner=owner)
            scope = active_recompute_scope()
            if scope is not None and scope.is_recompute:
                result = backward_overlap.overlapped_ep_expert_block(
                    tokens, gates, gate_up, down, received, owner, plan
                )
                recomputed.append(result.detach())
                return result
            recv_x, _, recv_weights, h, _ = received
            if recv_x.shape[0]:
                sorted_tokens = moe_permute.MoEGatherPermute.apply(recv_x, plan.token_indices, plan.inv_map)
                packed = grouped_mm(sorted_tokens, gate_up, offs=plan.offsets)
                act = fused_glu._FusedPackedGLU.apply(packed, owner._fused_glu_mul)
                expert_out = grouped_mm(act, down, offs=plan.offsets)
                sorted_weights = plan.permute_weights(recv_weights).to(tokens.dtype)
                recv_x = moe_permute.MoEWeightedUnpermute.apply(
                    expert_out, sorted_weights, plan.token_indices, plan.inv_map
                )
            return dispatcher.combine(recv_x, recv_weights, h, owner=owner)

        if skip_gather is None:
            output = forward(hidden, routing)
        else:
            monkeypatch.setenv("HALO_OPT_EP_SKIP_REPLAY_GATHER", str(int(skip_gather)))
            output = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))(forward, hidden, routing)
        assert events == ["dispatch", "combine"]
        grad_out = torch.randn(hidden.shape, generator=rng, dtype=hidden.dtype)
        output.backward(grad_out)
        if skip_gather is not None:
            assert events == ["dispatch", "combine", "reverse_dispatch", "reverse_combine_async", "wait"]
            assert len(recomputed) == 1
            assert torch.equal(recomputed[0].view(torch.uint8), output.detach().view(torch.uint8))
        return (output.detach(), hidden.grad, routing.grad, gate_up.grad, down.grad)

    eager = run(skip_gather=None)
    assert gather_passes == ([None] if receive == "mixed" else [])
    for skip_gather in (False, True):
        actual = run(skip_gather=skip_gather)
        expected_passes = [False] if skip_gather else [False, True]
        assert gather_passes == (expected_passes if receive == "mixed" else [])
        for name, expected, got in zip(("output", "hidden", "routing", "gate_up", "down"), eager, actual, strict=True):
            if receive == "empty" and name in ("gate_up", "down"):
                assert expected is got is None
            else:
                assert expected.shape == got.shape and expected.dtype == got.dtype, name
                assert torch.equal(expected.contiguous().view(torch.uint8), got.contiguous().view(torch.uint8)), name
                if receive == "mixed":
                    assert got.count_nonzero() > 0, name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
