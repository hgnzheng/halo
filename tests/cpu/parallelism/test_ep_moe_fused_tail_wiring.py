"""CPU checks of the grouped expert tail's autograd routing; CUDA kernel parity is a separate GPU check."""

import pytest
import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.fused_glu import GluCombine


class _OneExpert(compute.EPExpertComputeMixin, nn.Module):
    def __init__(self, combine):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(1, 16, 32))
        self.down_proj = nn.Parameter(torch.randn(1, 16, 16))
        self._fused_glu_mul = combine
        self._lowp = None
        self._expert_adapters_enabled = False
        self._expert_lora_attrs = frozenset()

    def _sort_tokens_for_grouped_mm(self, tokens, experts, weights, *, recv_counts):
        rows = tokens.shape[0]
        idx = torch.arange(rows)
        return tokens, torch.tensor([rows], dtype=torch.int32), idx, weights[:, 0], experts[:, 0], idx[:, None]

    def _grouped_mm(self, mat_a, mat_b, *, offs=None, lowp=True):
        return mat_a @ mat_b[0]


@pytest.mark.parametrize("combine", [GluCombine.silu(), GluCombine.gelu_tanh()])
def test_down_only_fusion_is_used_below_recompute_threshold_and_preserves_gradients(combine, monkeypatch):
    torch.manual_seed(8)
    layer = _OneExpert(combine)
    tokens = torch.randn(5, 16, requires_grad=True)
    weights = torch.rand(5, 1, requires_grad=True)
    experts = torch.zeros(5, 1, dtype=torch.long)
    calls = []

    def eager_tail(gate_up, down, offs, activation):
        calls.append(activation)
        return activation.packed(gate_up) @ down[0]

    # Exercise the CUDA-only selection branch with CPU arithmetic; this does not verify Triton kernels.
    monkeypatch.setenv("HALO_OPT_SMALL_MOE_TAIL", "1")
    monkeypatch.setattr(_OneExpert, "_can_use_fused_packed_moe_tail", lambda self, x: True)
    monkeypatch.setattr(compute, "fused_packed_glu_down", eager_tail)
    monkeypatch.setattr(compute, "moe_recompute_expert_out_elems", lambda: 160_000_000)
    inputs = (tokens, weights, layer.gate_up_proj, layer.down_proj)
    fused = layer._compute_experts_grouped(tokens, experts, weights, torch.float32, recv_counts=None)
    fused_grads = torch.autograd.grad(fused.square().sum(), inputs)
    assert calls == [combine]

    monkeypatch.setattr(_OneExpert, "_can_use_fused_packed_moe_tail", lambda self, x: False)
    plain = layer._compute_experts_grouped(tokens, experts, weights, torch.float32, recv_counts=None)
    plain_grads = torch.autograd.grad(plain.square().sum(), inputs)
    torch.testing.assert_close(fused, plain, rtol=0, atol=0)
    for actual, expected in zip(fused_grads, plain_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cpu_never_selects_triton_tail():
    layer = _OneExpert(GluCombine.silu())
    assert not layer._can_use_fused_packed_moe_tail(torch.randn(5, 16))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
