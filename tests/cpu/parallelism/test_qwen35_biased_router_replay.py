#!/usr/bin/env python
"""Qwen3.5 biased routing keeps native hook outputs and replays only selected IDs."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope, scoped_checkpoint_func


def _layer(dtype=torch.float32):
    layer = EPQwen3_5MoELayer.__new__(EPQwen3_5MoELayer)
    nn.Module.__init__(layer)
    layer.top_k = 2
    layer.fp32_router = dtype == torch.float32
    layer._forced_topk_indices = None
    layer.gate = Qwen3_5MoeTopKRouter(
        Qwen3_5MoeTextConfig(hidden_size=2, num_experts=5, num_experts_per_tok=layer.top_k)
    ).to(dtype)
    with torch.no_grad():
        layer.gate.weight.copy_(torch.tensor([[1, 0], [1, 0], [1, 0], [0, 1], [-1, 0]]))
    layer.balancing_biases = torch.tensor([0.5, 0.5, 0.5, -0.25, 2.0])
    return layer


@pytest.mark.parametrize("use_reentrant", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_biased_id_replay_matches_native_routes_and_gradients(monkeypatch, use_reentrant, dtype):
    layer = _layer(dtype)
    scoped = scoped_checkpoint_func(partial(checkpoint, use_reentrant=use_reentrant))

    def run():
        layer.zero_grad(set_to_none=True)
        hidden = torch.tensor([[2, 1], [-1, 2], [1, -3]], dtype=torch.bfloat16, requires_grad=True)
        calls = []
        native_topk = torch.topk

        def topk(*args, **kwargs):
            calls.append(active_recompute_scope().is_recompute)
            return native_topk(*args, **kwargs)

        with patch.object(torch, "topk", side_effect=topk):
            ids, weights = scoped(layer._route_hidden_states, hidden)
            weights.backward(torch.tensor([[0.75, -0.25], [0.5, 2.0], [-1.0, 0.5]]))
        return (ids, weights.detach(), hidden.grad, layer.gate.weight.grad), calls

    monkeypatch.setenv("HALO_OPT_REPLAY_BIASED_ROUTER", "0")
    want, native_calls = run()
    monkeypatch.delenv("HALO_OPT_REPLAY_BIASED_ROUTER")
    got, fast_calls = run()

    assert native_calls[:2] == [False, False]
    if use_reentrant:
        assert native_calls == [False, False, True, True]
    assert fast_calls == [False]
    assert torch.equal(got[0][:, 0], torch.full((3,), 4))  # The bias moves expert 4 ahead of the tied experts.
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    assert got[2].abs().sum() > 0 and got[3].abs().sum() > 0


def test_replay_uses_saved_ids_and_live_logits(monkeypatch):
    monkeypatch.setenv("HALO_OPT_REPLAY_BIASED_ROUTER", "1")
    layer, scope = _layer(), RecomputeScope()
    first = torch.tensor([[2.0, 1.0]])
    live = torch.tensor([[3.0, -2.0]], requires_grad=True)
    with scope:
        selected, _ = layer._route_hidden_states(first)
    layer.balancing_biases = torch.tensor([-20.0, -21.0, -22.0, 20.0, -24.0])
    fresh_ids, _ = layer._route_router_choice_or_biased(live)
    assert not torch.equal(fresh_ids, selected)
    with scope, patch.object(torch, "topk", wraps=torch.topk) as topk:
        replayed, weights = layer._route_hidden_states(live)
    assert topk.call_count == 0
    assert torch.equal(replayed, selected)
    logits = torch.nn.functional.linear(live, layer.gate.weight)
    assert torch.equal(weights, logits.gather(-1, selected).softmax(-1))


@pytest.mark.parametrize("observer", ["forward_hook", "pre_hook", "output_router_logits", "forced_routing"])
def test_an_observed_or_forced_route_uses_native_forward(monkeypatch, observer):
    monkeypatch.setenv("HALO_OPT_REPLAY_BIASED_ROUTER", "1")
    layer = _layer()
    hidden = torch.tensor([[2.0, 1.0]], requires_grad=True)
    kwargs = {}
    seen = []
    if observer == "forward_hook":
        layer.gate.register_forward_hook(lambda _module, _args, output: seen.append(output))
    elif observer == "pre_hook":
        layer.gate.register_forward_pre_hook(lambda _module, args: seen.append(args[0]))
    elif observer == "output_router_logits":
        kwargs["output_router_logits"] = True
    else:
        layer._forced_topk_indices = torch.tensor([[1, 0]])
        layer._forced_cursor = 0
        layer._forced_consumed_total = 0
        layer._replay_flip_counts = None

    scoped = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))
    with patch.object(torch, "topk", wraps=torch.topk) as topk:
        ids, weights = scoped(partial(layer._route_hidden_states, **kwargs), hidden)
        weights[:, 0].sum().backward()
    assert topk.call_count == 4
    if observer == "forward_hook":
        assert len(seen) == 2
        for logits, native_weights, native_ids in seen:
            assert logits.shape == (1, 5)
            assert native_weights.shape == native_ids.shape == (1, 2)
            assert 4 not in native_ids
            assert 4 in ids
    elif observer == "pre_hook":
        assert len(seen) == 2 and all(torch.equal(x, hidden) for x in seen)
    elif observer == "forced_routing":
        assert torch.equal(ids, layer._forced_topk_indices)
        assert layer._forced_consumed_total == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
