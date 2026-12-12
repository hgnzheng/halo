"""CPU interpreter and offline Hopper checks for the Lightning EP8 router."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import nemotron_router
from tests.common.repo import probe_findings


def _route(logits, bias):
    ids, scores = nemotron_router.LightningRoute.apply(logits, bias)
    return ids, scores / (scores.sum(-1, keepdim=True) + 1e-20) * 2.5


def _reference(logits, bias):
    scores = logits.sigmoid()
    rank = scores + bias
    # PyTorch's CPU topk and CUDA topk do not promise the same order. Reconstruct CUDA's
    # unsorted order to align each upstream gradient with its selected expert.
    cutoff = rank.topk(6).values[:, -1:]
    ids = torch.arange(128).expand_as(rank)
    keys = torch.where(rank > cutoff, ids, torch.where(rank == cutoff, ids + 128, 256))
    selected = keys.argsort()[:, :6]
    p = scores.gather(1, selected)
    return selected, p / (p.sum(-1, keepdim=True) + 1e-20) * 2.5


def _full_width(seed):
    torch.manual_seed(seed)
    x = torch.randn(17, 2688, dtype=torch.bfloat16, requires_grad=True)
    gate = (torch.randn(128, 2688, dtype=torch.bfloat16) / 2688**0.5).requires_grad_()
    bias = torch.randn(128) * 0.2
    logits = x.float() @ gate.float().T
    inputs = x, gate, logits
    indices, weights = _route(logits, bias)
    grad = torch.randn(6, 17).T
    actual = torch.autograd.grad(weights, inputs, grad, retain_graph=True)

    expected, reference = _reference(logits, bias)
    assert torch.equal(indices, expected)
    assert torch.equal(weights, reference)
    oracle = torch.autograd.grad(reference, inputs, grad)
    for result, expected_grad in zip(actual, oracle, strict=True):
        assert torch.equal(result, expected_grad)


def _parity():
    for seed in range(5):
        _full_width(seed)
        torch.manual_seed(seed)
        x = torch.randn(17, 64, dtype=torch.bfloat16, requires_grad=True)
        gate = torch.randn(128, 64, dtype=torch.bfloat16, requires_grad=True)
        bias = torch.randn(128) * 0.2
        logits = x.float() @ gate.float().T
        expected, reference = _reference(logits, bias)
        indices, weights = _route(logits, bias)
        assert torch.equal(indices, expected)
        assert torch.equal(weights.bfloat16(), reference.bfloat16())
        scores = logits.sigmoid()
        picked = (scores + bias).topk(6, sorted=False).indices
        assert torch.equal(indices.sort().values, picked.sort().values)
        native = scores.gather(1, picked)
        native = native / (native.sum(dim=1, keepdim=True) + 1e-20) * 2.5
        actual_gates = torch.zeros_like(logits).scatter(1, indices, weights)
        native_gates = torch.zeros_like(logits).scatter(1, picked, native)
        assert torch.equal(actual_gates.bfloat16(), native_gates.bfloat16())
        grad = torch.randn(6, 17).T
        dx, dw = torch.autograd.grad(weights, (x, gate), grad, retain_graph=True)
        dx_ref, dw_ref = torch.autograd.grad(reference, (x, gate), grad)
        assert torch.equal(dx, dx_ref)
        assert torch.equal(dw, dw_ref)

    logits = torch.zeros(3, 128)
    logits[1, [127, 37]] = 1.0
    logits[2] = -50.0
    bias = torch.zeros(128)
    expected, reference = _reference(logits, bias)
    indices, weights = _route(logits, bias)
    assert indices[1].tolist() == [37, 127, 0, 1, 2, 3]
    assert torch.equal(indices, expected)
    assert torch.equal(weights, reference)


def test_router_bf16_parity_and_cutoff_ties():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_nemotron_router import _parity
_parity()
print("ROUTER_FINDINGS:")
"""
    assert probe_findings(script, "ROUTER_FINDINGS:") == []


def test_router_compiles_for_hopper():
    for kernel in (nemotron_router._select, nemotron_router._scatter_grad):
        signature = {name: "*i64" if name == "Ids" else "*fp32" for name in kernel.arg_names}
        source = ASTSource(fn=kernel, signature=signature)
        asm = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 1}).asm
        assert asm["cubin"] and ".target sm_90" in asm["ptx"]


class _ReportsCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def test_selects_only_the_supported_native_router(monkeypatch):
    layer = EPNemotronHMoELayer.__new__(EPNemotronHMoELayer)
    torch.nn.Module.__init__(layer)
    layer.gate = torch.nn.Module()
    layer.gate.register_buffer("e_score_correction_bias", torch.zeros(128))
    layer.ep_size, layer.expert_tp_size = 8, 1
    layer.num_experts, layer.top_k = 128, 6
    layer.n_group = layer.topk_group = 1
    layer.norm_topk_prob = True
    layer.routed_scaling_factor = 2.5
    layer._forced_topk_indices = None
    flat = torch.zeros(3, 2688, dtype=torch.bfloat16)
    logits = torch.zeros(3, 128).as_subclass(_ReportsCuda)
    monkeypatch.setattr(layer, "_router_logits", lambda _: logits)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    selected = torch.rand(3, 6)
    monkeypatch.setattr(nemotron_router.LightningRoute, "apply", lambda x, bias: (bias, selected))
    fallback = object()
    monkeypatch.setattr(layer, "route_tokens_to_experts", lambda _: fallback)
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "1")
    ids, gates = layer._route_hidden_states(flat)
    assert ids is layer.gate.e_score_correction_bias
    assert torch.equal(gates, selected / selected.sum(1, keepdim=True) * 2.5)
    assert layer._route_hidden_states(flat.float()) is fallback
    assert layer._route_hidden_states(flat[:, :1024]) is fallback
    for name, value in [
        ("training", False),
        ("ep_size", 4),
        ("n_group", 2),
        ("norm_topk_prob", False),
        ("_forced_topk_indices", torch.zeros(3, 6, dtype=torch.long)),
    ]:
        with monkeypatch.context() as probe:
            probe.setattr(layer, name, value)
            assert layer._route_hidden_states(flat) is fallback
    monkeypatch.setenv("HALO_NEMOTRON_FUSED_ROUTER", "0")
    assert layer._route_hidden_states(flat) is fallback


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
