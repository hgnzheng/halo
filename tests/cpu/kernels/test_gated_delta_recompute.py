"""CPU unit tests for recompute-aware single-layer GDN state handoff and native zero-centered RMSNorm."""

from __future__ import annotations

import fla.ops.gated_delta_rule.chunk as gdc
import pytest
import torch
from liger_kernel.transformers.rms_norm import LigerRMSNormForQwen3Next
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

import halo.kernels.hub_kernel_dispatch  # noqa: F401
from halo.models.gated_delta_recompute import (
    _is_fla_chunk_gdn,
    patch_gdn_recompute_handoff,
    patch_qwen35_native_rmsnorm,
    qwen35_native_rmsnorm_forward,
    qwen35_rmsnorm_forward,
)
from halo.models.gradient_checkpointing import RecomputeScope


def _install_fake_gdn_kernels(monkeypatch: pytest.MonkeyPatch, counts: dict[str, int]) -> None:
    """Deterministic differentiable CPU surrogates for FLA's Triton GDN stage functions."""

    def fake_cumsum(x, chunk_size=64, scale=None, reverse=False, cu_seqlens=None, chunk_indices=None):
        counts["cumsum"] = counts.get("cumsum", 0) + 1
        s = 1.0 if scale is None else scale
        return x * s if not reverse else x.flip(1) * 0.5

    def fake_fwd_intra(k, v, g, beta, cu_seqlens=None, chunk_indices=None, chunk_size=64):
        counts["fwd_intra"] = counts.get("fwd_intra", 0) + 1
        A = (k.sum(-1, keepdim=True) * beta.unsqueeze(-1)).contiguous()
        w = k * (1.0 + g.unsqueeze(-1)) * beta.unsqueeze(-1)
        u = v * (1.0 + g.unsqueeze(-1))
        return w, u, A

    def fake_recompute_w_u(k, v, beta, A, g, cu_seqlens=None, chunk_indices=None):
        counts["recompute_w_u"] = counts.get("recompute_w_u", 0) + 1
        w = k * (1.0 + g.unsqueeze(-1)) * beta.unsqueeze(-1)
        u = v * (1.0 + g.unsqueeze(-1))
        return w, u

    def fake_fwd_h(k, w, u, g, initial_state=None, output_final_state=False, cu_seqlens=None, chunk_indices=None, state_v_first=False, chunk_size=64):
        counts["fwd_h"] = counts.get("fwd_h", 0) + 1
        h = (w.mean(dim=1, keepdim=True) + u.mean(dim=1, keepdim=True)) * 0.25
        v_new = u - 0.1 * w
        return h, v_new, None

    def fake_fwd_o(q, k, v, h, g, scale, cu_seqlens=None, chunk_indices=None, state_v_first=False, chunk_size=64):
        counts["fwd_o"] = counts.get("fwd_o", 0) + 1
        return (q * v + h) * scale

    def fake_bwd_dv_local(q, k, g, do, scale, cu_seqlens=None, chunk_indices=None, chunk_size=64):
        return do * scale * (1.0 + g.unsqueeze(-1))

    def fake_bwd_dhu(q, k, w, g, h0, dht, do, dv, scale, cu_seqlens=None, chunk_indices=None, state_v_first=False, chunk_size=64):
        dh = (do * w).mean(dim=1, keepdim=True) * scale
        return dh, None, dv + 0.05 * w

    def fake_bwd_dqkwg(q, k, v, w, g, h, dv, do, dh, scale, cu_seqlens=None, chunk_indices=None, state_v_first=False, chunk_size=64):
        dq = do * v * scale
        dk = (dv * k + dh) * scale
        dw = dv * 0.2 + h * 0.1
        dg = (do * q).sum(-1) * scale
        return dq, dk, dw, dg

    def fake_wy_bwd(k, v, beta, g, A, dw, du, cu_seqlens=None, chunk_indices=None):
        dk2 = dw * beta.unsqueeze(-1)
        dv = du * (1.0 + g.unsqueeze(-1))
        db = (dw * k).sum(-1) + A.squeeze(-1) * 0.01
        dg2 = (du * v).sum(-1)
        return dk2, dv, db, dg2

    monkeypatch.setattr(gdc, "chunk_local_cumsum", fake_cumsum)
    monkeypatch.setattr(gdc, "chunk_gated_delta_rule_fwd_intra", fake_fwd_intra)
    monkeypatch.setattr(gdc, "recompute_w_u_fwd", fake_recompute_w_u)
    monkeypatch.setattr(gdc, "chunk_gated_delta_rule_fwd_h", fake_fwd_h)
    monkeypatch.setattr(gdc, "chunk_fwd_o", fake_fwd_o)
    monkeypatch.setattr(gdc, "chunk_bwd_dv_local", fake_bwd_dv_local)
    monkeypatch.setattr(gdc, "chunk_gated_delta_rule_bwd_dhu", fake_bwd_dhu)
    monkeypatch.setattr(gdc, "chunk_bwd_dqkwg", fake_bwd_dqkwg)
    monkeypatch.setattr(gdc, "prepare_wy_repr_bwd", fake_wy_bwd)


def test_gdn_recompute_handoff_skips_redundant_bwd_recompute_with_exact_parity(monkeypatch: pytest.MonkeyPatch):
    patch_gdn_recompute_handoff()
    torch.manual_seed(0)
    B, T, H, D = 1, 16, 4, 8
    q0 = torch.randn(B, T, H, D, dtype=torch.float32)
    k0 = torch.randn(B, T, H, D, dtype=torch.float32)
    v0 = torch.randn(B, T, H, D, dtype=torch.float32)
    g0 = -torch.rand(B, T, H, dtype=torch.float32)
    b0 = torch.rand(B, T, H, dtype=torch.float32)
    do = torch.randn(B, T, H, D, dtype=torch.float32)

    # 1. Baseline: handoff disabled -> backward must run recompute_w_u_fwd and a second fwd_h.
    monkeypatch.setenv("HALO_OPT_GDN_RECOMPUTE_HANDOFF", "0")
    counts_base: dict[str, int] = {}
    _install_fake_gdn_kernels(monkeypatch, counts_base)
    inputs_base = [t.clone().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
    scope = RecomputeScope()
    with scope:  # pass 1 (no grad)
        with torch.no_grad():
            gdc.ChunkGatedDeltaRuleFunction.apply(*inputs_base, 0.25, None, False)
    with scope:  # pass 2 (recompute)
        out_base, _ = gdc.ChunkGatedDeltaRuleFunction.apply(*inputs_base, 0.25, None, False)
    out_base.backward(do)
    assert counts_base["recompute_w_u"] == 1
    assert counts_base["fwd_h"] == 3  # pass1 + recompute + backward!

    # 2. Handoff enabled: pass 1 saves nothing, recompute hands (w, h, v_new) directly to backward!
    monkeypatch.setenv("HALO_OPT_GDN_RECOMPUTE_HANDOFF", "1")
    counts_opt: dict[str, int] = {}
    _install_fake_gdn_kernels(monkeypatch, counts_opt)
    inputs_opt = [t.clone().requires_grad_(True) for t in (q0, k0, v0, g0, b0)]
    scope2 = RecomputeScope()
    with scope2:  # pass 1
        with torch.no_grad():
            gdc.ChunkGatedDeltaRuleFunction.apply(*inputs_opt, 0.25, None, False)
    with scope2:  # pass 2 (recompute)
        out_opt, _ = gdc.ChunkGatedDeltaRuleFunction.apply(*inputs_opt, 0.25, None, False)
    out_opt.backward(do)

    assert counts_opt.get("recompute_w_u", 0) == 0, "handoff must skip recompute_w_u_fwd in backward"
    assert counts_opt["fwd_h"] == 2, "handoff must eliminate the 3rd chunk_gated_delta_rule_fwd_h call"
    assert torch.equal(out_opt, out_base)
    for g_opt, g_base in zip([t.grad for t in inputs_opt], [t.grad for t in inputs_base], strict=True):
        assert torch.equal(g_opt, g_base), "handoff gradients must be bit-identical"


def test_gdn_handoff_inactive_outside_recompute(monkeypatch: pytest.MonkeyPatch):
    """Outside a checkpoint recompute pass, handoff stays off so no extra activations persist across layers."""
    patch_gdn_recompute_handoff()
    monkeypatch.setenv("HALO_OPT_GDN_RECOMPUTE_HANDOFF", "1")
    counts: dict[str, int] = {}
    _install_fake_gdn_kernels(monkeypatch, counts)
    torch.manual_seed(1)
    xs = [torch.randn(1, 8, 2, 4, requires_grad=True) for _ in range(3)]
    g = -torch.rand(1, 8, 2, requires_grad=True)
    b = torch.rand(1, 8, 2, requires_grad=True)
    out, _ = gdc.ChunkGatedDeltaRuleFunction.apply(*xs, g, b, 0.5, None, False)
    out.sum().backward()
    assert counts["recompute_w_u"] == 1
    assert counts["fwd_h"] == 2  # normal fwd + normal bwd (not cached across layers)


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_qwen35_native_rmsnorm_matches_eager_fwd_and_bwd(weight_dtype: torch.dtype):
    torch.manual_seed(42)
    ref = Qwen3_5MoeRMSNorm(64, eps=1e-6)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(64) * 0.1)
    ref = ref.to(dtype=weight_dtype)

    x_ref = torch.randn(2, 16, 64, dtype=torch.bfloat16, requires_grad=True)
    x_nat = x_ref.detach().clone().requires_grad_(True)
    nat = Qwen3_5MoeRMSNorm(64, eps=1e-6).to(dtype=weight_dtype)
    with torch.no_grad():
        nat.weight.copy_(ref.weight)

    y_ref = ref(x_ref)
    y_nat = qwen35_native_rmsnorm_forward(nat, x_nat)
    assert y_nat.dtype == torch.bfloat16
    assert torch.equal(y_nat, y_ref), "FP32-promoted native RMSNorm must match eager output bit-for-bit"

    dy = torch.randn_like(y_ref)
    y_ref.backward(dy)
    y_nat.backward(dy)
    assert torch.allclose(x_nat.grad.float(), x_ref.grad.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(nat.weight.grad.float(), ref.weight.grad.float(), atol=2e-2, rtol=1e-2)


def test_device_aware_wrapper_resolves_to_fla_chunk_gdn():
    assert _is_fla_chunk_gdn(modeling_qwen3_5_moe.torch_chunk_gated_delta_rule, gdc.chunk_gated_delta_rule)


def test_native_rmsnorm_patch_does_not_mutate_shared_liger_subclass(monkeypatch: pytest.MonkeyPatch):
    orig_liger_fwd = LigerRMSNormForQwen3Next.forward
    monkeypatch.setattr(modeling_qwen3_5_moe, "Qwen3_5MoeRMSNorm", LigerRMSNormForQwen3Next)
    assert patch_qwen35_native_rmsnorm() is True
    assert LigerRMSNormForQwen3Next.forward is orig_liger_fwd
    assert modeling_qwen3_5_moe.Qwen3_5MoeRMSNorm is not LigerRMSNormForQwen3Next
    assert modeling_qwen3_5_moe.Qwen3_5MoeRMSNorm.forward is qwen35_rmsnorm_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
