"""Exercise split dispatch, FP32 gradient reduction and asynchronous optimizer staging on CPU."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from halo.callbacks import gradient_checkpointing_plan as planner
from halo.distributed import grad_reduce
from halo.distributed.expert_parallel.moe_layer import compute
from halo.models.gradient_checkpointing import RecomputeScope
from halo.optimizers import adamw_bf16
from tests.cpu.parallelism.test_qwen_ep_bwd_dw_overlap import (
    LOCAL_EXPERTS,
    MIXED_ROUTES,
    REMOTE_ROUTES,
    _checkpointed_layer,
    _Completion,
    _LocalRankBackend,
)


class _TwoRanks(_LocalRankBackend):
    """Use the native source-major row order and poison outputs until their event fires."""

    supports_two_chunk_dispatch = True

    def dispatch_forward(self, x, topk_idx, topk_weights):
        self.log.append("dispatch")
        rows = ((topk_idx >= 0) & (topk_idx < LOCAL_EXPERTS)).any(-1).nonzero().flatten()
        idx = topk_idx[rows]
        ids = idx.masked_fill(idx >= LOCAL_EXPERTS, -1)
        count = torch.bincount(ids[ids >= 0], minlength=LOCAL_EXPERTS)
        handle = (torch.tensor([[len(rows)]]), rows, len(x))
        return x[rows], ids, topk_weights[rows], handle, tuple(count.tolist())

    def dispatch_forward_async(self, *args):
        x, *received = self.dispatch_forward(*args)
        pending = torch.full_like(x, float("nan"))
        return (pending, *received), _Completion(self.log, (pending,), (x,))

    def _restore_rows(self, tensor, handle):
        return tensor.new_zeros((handle[2], tensor.shape[1])).index_copy_(0, handle[1], tensor)

    def combine_backward(self, grad_combined_x, handle):
        self.log.append("cached_dispatch")
        return grad_combined_x[handle[1]]


@pytest.mark.parametrize("routes", [MIXED_ROUTES, REMOTE_ROUTES, MIXED_ROUTES[:3], [[0, 1]]])
def test_split_exact_gradients(monkeypatch, routes):
    ids = torch.tensor(routes)
    results = []
    for split in (False, True):
        log = []

        def invoke(layer, checkpointed, routed, hidden, routing, grad_out):
            layer.dispatcher.backend = _TwoRanks(layer.dispatcher, log, supports_async=True)
            original = layer._compute_experts

            def compute_half(*args, **kwargs):
                log.append("compute")
                return original(*args, **kwargs)

            layer._compute_experts = compute_half
            return checkpointed(routed, hidden, routing)

        with monkeypatch.context() as m:
            m.setenv("HALO_OPT_HF_TWO_CHUNK_EP", str(int(split)))
            m.setenv("HALO_OPT_EP_BWD_DW_OVERLAP", "1")
            run = _checkpointed_layer(m, ids, log, run_checkpoint=invoke)
            if split:
                assert log == [
                    "dispatch",
                    "dispatch",
                    "compute",
                    "wait",
                    "reverse_combine_async",
                    "compute",
                    "wait",
                    "combine",
                ]
            run.output.backward(run.grad_out)
            if split and routes != REMOTE_ROUTES:
                assert log[-6:] == [
                    "reverse_combine_async",
                    "reverse_combine_async",
                    "dW_down",
                    "dW_gate_up",
                    "wait",
                    "wait",
                ]
            results.append([run.output] + [x.grad for x in run.inputs])
    for left, right in zip(*results, strict=True):
        if left is None:
            assert right is None
        else:
            assert torch.equal(left, right)


def test_bank_lifetime():
    layer = SimpleNamespace(_hf_direct_cast_grad=False, gate_up_proj=torch.nn.Parameter(torch.randn(4, 8)))
    cast = compute.EPExpertComputeMixin._cast_expert_weight
    with torch.no_grad(), compute.fresh_routing_sort_plans():
        a = cast(layer, "gate_up_proj", torch.bfloat16)
        assert a is cast(layer, "gate_up_proj", torch.bfloat16)
    with torch.no_grad(), compute.fresh_routing_sort_plans():
        assert a is not cast(layer, "gate_up_proj", torch.bfloat16)


def test_price_replay_parameters(monkeypatch):
    def invoke(layer, checkpointed, routed, hidden, routing, grad_out):
        layer._halo_price_eager_activations = True
        scope = RecomputeScope()
        with torch.no_grad(), scope:
            original = routed(hidden, routing)
        with scope:
            replay = routed(hidden, routing)
        assert torch.equal(replay, original)
        return replay

    monkeypatch.setenv("HALO_OPT_HF_PRICE_MASTER", "1")
    run = _checkpointed_layer(monkeypatch, torch.tensor(MIXED_ROUTES), [], run_checkpoint=invoke)
    run.output.backward(run.grad_out)
    assert len(run.casts) == 2
    assert all(x.grad is not None for x in run.inputs)


def test_no_staging_wait(monkeypatch):
    original = torch.zeros(2048, dtype=torch.uint8)
    staging = [(original, SimpleNamespace(query=lambda: False))]
    sentinel = object()
    allocate = torch.empty_like
    monkeypatch.setattr(torch, "empty_like", lambda x, pin_memory: allocate(x))
    monkeypatch.setattr(torch.cuda, "Event", lambda: sentinel)
    new, event = adamw_bf16._acquire_tables(staging, 0, 4)
    assert event is sentinel and new.data_ptr() != original.data_ptr()
    new.fill_(23)
    assert not original.any()


def test_fp32_bucket_direct_conversion(monkeypatch):
    calls = []

    def reduce(x, **kw):
        calls.append(x)
        x.mul_(3)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    grads = [torch.randn(n, dtype=torch.bfloat16) for n in (13, 29, 129)]
    want = [g.float().mul(3).div(8).bfloat16() for g in grads]
    pending = grad_reduce._launch_flat_chunk(grads, op=dist.ReduceOp.SUM, group=None, fp32=True)
    assert pending.flat is pending.buf is calls[0] and pending.flat.dtype == torch.float32
    grad_reduce._finish_flat_chunk(pending, divisor=8)
    assert all(torch.equal(g, w) for g, w in zip(grads, want, strict=True))


@pytest.mark.parametrize("peer", [0, 1])
def test_split_admission_across_layers(monkeypatch, peer):
    layers = [SimpleNamespace(supports_split_experts=lambda: True) for _ in range(40)]
    monkeypatch.setattr(planner, "named_ep_layers", lambda _: list(enumerate(layers)))
    votes = []

    def agree(local):
        votes.append(local)
        return [min(peer, local[0])]

    monkeypatch.setattr(planner, "rank_min", agree)
    planner._admit_split_experts(None, SimpleNamespace(bf16=True))
    assert votes == [[1]]
    assert all(m._split_admitted == bool(peer) for m in layers)
    layers[9].supports_split_experts = lambda: False
    planner._admit_split_experts(None, SimpleNamespace(bf16=True))
    assert votes[-1] == [0] and not any(m._split_admitted for m in layers)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
