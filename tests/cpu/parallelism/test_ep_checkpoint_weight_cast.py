#!/usr/bin/env python
"""Reentrant checkpoint lifetime and gradients of the cached expert-weight casts."""

from __future__ import annotations

import functools
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import compute
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from halo.optimizers.adamw_bf16 import AdamWBF16


def _weight(grad_dtype=torch.bfloat16):
    weight = torch.nn.Parameter(torch.linspace(-2.3, 1.9, 24).view(2, 3, 4))
    weight.grad_dtype = grad_dtype
    return weight


class _ExpertBank(compute.EPExpertComputeMixin):
    def __init__(self, *, fsdp_managed=False):
        self._use_grouped_mm = True
        self.fp32_experts = True
        self.ep_config = SimpleNamespace(experts_fsdp_managed=fsdp_managed)
        self.gate_up_proj = _weight()
        self.casts = []

    def _grouped_mm(self, tokens, weight, **_kwargs):
        scope = active_recompute_scope()
        self.casts.append((weight.data_ptr(), type(weight.grad_fn).__name__, scope.is_recompute if scope else None))
        return torch.bmm(tokens, weight)

    def project(self, tokens):
        flat = tokens.flatten(0, 1)
        with self._expert_weight_cast_scope(flat, torch.bfloat16):
            return self._expert_base_proj(tokens, "gate_up_proj", None, torch.bfloat16)


def _checkpoint(*, use_reentrant=True):
    return scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=use_reentrant))


def _tokens(rows=2):
    return torch.linspace(-0.5, 0.5, 2 * rows * 3, dtype=torch.bfloat16).view(2, rows, 3).requires_grad_()


@pytest.mark.parametrize("grad_dtype", [torch.float32, torch.bfloat16])
def test_cached_cast_matches_native_leaf_hooks_and_adamw_update(grad_dtype):
    native, reused = _weight(grad_dtype), _weight(grad_dtype)
    output_grad = torch.linspace(-0.7, 2.1, native.numel(), dtype=torch.bfloat16).view_as(native)
    observed = []
    for weight, use_cache in [(native, False), (reused, True)]:
        optimizer = AdamWBF16([("gate_up_proj", weight)], lr=0.01)
        hook_grads = []
        weight.register_hook(lambda grad: hook_grads.append(grad.clone()))
        weight.register_post_accumulate_grad_hook(lambda p: hook_grads.append(p.grad.clone()))
        cast = weight.to(torch.bfloat16)
        if use_cache:
            cached_value = cast.detach()
            cast = compute._ReuseCastWeightFn.apply(weight, cached_value)
            assert cast.data_ptr() == cached_value.data_ptr()
        cast.backward(output_grad)
        assert len(hook_grads) == 2
        assert weight.grad.dtype == hook_grads[0].dtype == hook_grads[1].dtype == grad_dtype
        observed.append([*hook_grads, weight.grad.clone()])
        optimizer.step()
    for first, second in zip(*observed, strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(native, reused, rtol=0, atol=0)


def test_reentrant_forward_reuses_and_releases_each_frame_cast(monkeypatch):
    monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "1")
    monkeypatch.setattr(compute, "_cast_budget", lambda _device: 1 << 30)
    layer, baseline = _ExpertBank(), _ExpertBank()
    # Recompute the frames in reverse order, as a pair of outstanding microbatches would.
    run = _checkpoint()
    first, second = _tokens(), _tokens()
    first_out = run(layer.project, first)
    second_out = run(layer.project, second)
    first_ptr, second_ptr = [entry[0] for entry in layer.casts]
    assert first_ptr != second_ptr
    assert len(compute._live_expert_weight_casts) == 2

    second_out.sum().backward()
    assert len(compute._live_expert_weight_casts) == 1
    first_out.sum().backward()
    assert not compute._live_expert_weight_casts
    assert [entry[0] for entry in layer.casts] == [first_ptr, second_ptr, second_ptr, first_ptr]
    assert [entry[2] for entry in layer.casts] == [False, False, True, True]
    for _, grad_fn, _ in layer.casts[2:]:
        assert grad_fn == "_ReuseCastWeightFnBackward"

    monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "0")
    ref_first, ref_second = _tokens(), _tokens()
    run(baseline.project, ref_second).sum().backward()
    run(baseline.project, ref_first).sum().backward()
    for actual, expected in [(first.grad, ref_first.grad), (second.grad, ref_second.grad)]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(layer.gate_up_proj.grad, baseline.gate_up_proj.grad, rtol=0, atol=0)


@pytest.mark.parametrize("update", ["version", "storage", "parameter"])
def test_recompute_rejects_a_changed_master(monkeypatch, update):
    monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "1")
    monkeypatch.setattr(compute, "_cast_budget", lambda _device: 1 << 30)
    layer = _ExpertBank()
    tokens = _tokens()
    out = _checkpoint()(layer.project, tokens)
    entry = next(iter(compute._live_expert_weight_casts))
    original_ptr = entry.cast.data_ptr()
    with torch.no_grad():
        if update == "version":
            layer.gate_up_proj.add_(5)
        elif update == "storage":
            layer.gate_up_proj.data = layer.gate_up_proj + 5
        else:
            layer.gate_up_proj = torch.nn.Parameter(layer.gate_up_proj + 5)
            layer.gate_up_proj.grad_dtype = torch.bfloat16
    out.sum().backward()

    assert layer.casts[1][0] != original_ptr
    assert layer.casts[1][1] == "ToCopyBackward0"
    ref = _tokens()
    torch.bmm(ref, layer.gate_up_proj.detach().to(torch.bfloat16)).sum().backward()
    torch.testing.assert_close(tokens.grad, ref.grad, rtol=0, atol=0)


def test_abandoned_checkpoint_drops_its_cast(monkeypatch):
    monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "1")
    monkeypatch.setattr(compute, "_cast_budget", lambda _device: 1 << 30)
    layer = _ExpertBank()
    out = _checkpoint()(layer.project, _tokens())
    entry_ref = weakref.ref(next(iter(compute._live_expert_weight_casts)))
    del out
    gc.collect()
    assert entry_ref() is None


@pytest.mark.parametrize(
    "guard", ["default", "flag", "long_context", "managed", "non_reentrant", "no_grad", "headroom", "budget"]
)
def test_weight_cast_guard_keeps_native_path(monkeypatch, guard):
    if guard == "default":
        monkeypatch.delenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", raising=False)
    else:
        monkeypatch.setenv("HALO_OPT_REUSE_EP_BF16_WEIGHTS", "0" if guard == "flag" else "1")
    budget = {"headroom": 0, "budget": 1}.get(guard, 1 << 30)
    monkeypatch.setattr(compute, "_cast_budget", lambda _device: budget)
    layer = _ExpertBank(fsdp_managed=guard == "managed")
    tokens = _tokens(rows=4096 if guard == "long_context" else 2)
    if guard == "long_context":
        monkeypatch.setattr(compute, "EXPERT_CHECKPOINT_INPUT_BUDGET", tokens.nbytes)
    with torch.set_grad_enabled(guard != "no_grad"):
        out = _checkpoint(use_reentrant=guard != "non_reentrant")(layer.project, tokens)
    assert not compute._live_expert_weight_casts
    if guard != "no_grad":
        out.sum().backward()
        differentiable_casts = [grad_fn for _, grad_fn, _ in layer.casts if grad_fn != "NoneType"]
        assert differentiable_casts and set(differentiable_casts) == {"ToCopyBackward0"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
