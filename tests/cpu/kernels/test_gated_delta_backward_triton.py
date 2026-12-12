"""Dispatch contracts and CPU-interpreted two-pass gated backward parity."""

import types

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.gated_delta_backward import (
    TorchGatedBackwardBackend,
    TritonHopperGatedBackwardBackend,
)
from halo.kernels.gated_delta_backward_triton import gated_bwd_dk_dg, gated_bwd_dq_dw_scores
from tests.common.repo import probe_findings


def test_priority_and_kill_switch(monkeypatch):
    assert TritonHopperGatedBackwardBackend.priority + 1 == TorchGatedBackwardBackend.priority
    monkeypatch.setenv("HALO_TRITON_GATED_BWD", "0")
    accepted, reason = TritonHopperGatedBackwardBackend().chunk_bwd_dqkwg_verifier(None, None, None, None, None, None)
    assert not accepted and "disabled" in reason


@pytest.mark.parametrize("enabled", [True, False])
def test_hopper_dispatch_requires_supported_inputs(monkeypatch, enabled):
    monkeypatch.setenv("HALO_TRITON_GATED_BWD", "1")
    monkeypatch.setattr("halo.kernels.gated_delta_backward.uses_torch_gated_backward", lambda: enabled)
    tensor = types.SimpleNamespace(device=types.SimpleNamespace(type="cuda"), dtype=torch.bfloat16)
    backend = TritonHopperGatedBackwardBackend()
    assert backend.chunk_bwd_dqkwg_verifier(*([tensor] * 6), g=tensor)[0] is enabled
    assert not backend.chunk_bwd_dqkwg_verifier(*([tensor] * 6))[0]
    assert not backend.chunk_bwd_dqkwg_verifier(*([tensor] * 6), g=tensor, g_gamma=tensor)[0]


@pytest.mark.parametrize("value_first", [False, True])
def test_offline_sm90_compilation_uses_no_wgmma(value_first):
    """Compile for the actual Qwen dimensions without loading a GPU driver."""
    common = {
        "T": 2048,
        "H": 16,
        "HV": 32,
        "K": 128,
        "V": 128,
        "BT": 64,
        "BK": 128,
        "VF": value_first,
        "VARLEN": True,
    }
    for kernel in (gated_bwd_dq_dw_scores, gated_bwd_dk_dg):
        constants = common | ({"SCALE": 128**-0.5, "USE_DW": True} if kernel is gated_bwd_dq_dw_scores else {})
        if kernel is gated_bwd_dk_dg:
            constants["LOCAL_TILES"] = False
        signature = {
            name: "constexpr"
            if name in constants
            else "*i64"
            if name in ("Cu", "Ci")
            else "*fp32"
            if name in ("G", "Dg", "Dgq", "Hp", "Dh")
            else "*bf16"
            for name in kernel.arg_names
        }
        compiled = triton.compile(
            ASTSource(kernel, signature, constants),
            target=GPUTarget("cuda", 90, 32),
            options={"num_warps": 4, "num_stages": 2, "enable_fp_fusion": False},
        )
        assert "wgmma" not in compiled.asm["ptx"].lower()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("value_first", [False, True])
@pytest.mark.parametrize("dtype,key_dim,value_dim", [("float32", 16, 32), ("bfloat16", 48, 40)])
def test_interpreted_kernels_match_torch(packed, value_first, dtype, key_dim, value_dim):
    script = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch
from halo.kernels.gated_delta_backward_triton import gated_bwd_dq_dw_scores, gated_bwd_dk_dg
torch.manual_seed(7)
T, H, HV, K, V, BT = 35, 1, 2, {key_dim}, {value_dim}, 16
BK = max(16, 2**(K-1).bit_length())
dtype = torch.{dtype}
cu = torch.tensor([0, 9, 35]) if {packed} else None
ci = torch.tensor([[0, 0], [1, 0], [1, 1]]) if {packed} else None
chunks = 3
rand = lambda *s: torch.randn(*s) * 0.1
q, k = rand(1,T,H,K).to(dtype), rand(1,T,H,K).to(dtype)
v, do, dv = (rand(1,T,HV,V).to(dtype) for _ in range(3))
h, dh = (rand(chunks,HV,*((V,K) if {value_first} else (K,V))) for _ in range(2))
w = rand(1,T,HV,K).to(dtype)
g = -torch.arange(T).view(1,T,1).expand(1,T,HV).float() * 20
for use_dw in (False, True):
    expected = chunk_bwd_dqkwg_torch(q,k,v,do,h,dh,w=w if use_dw else None,
        dv=dv if use_dw else None,g=g,state_v_first={value_first},
        cu_seqlens=cu,chunk_indices=ci,chunk_size=BT)
    dq, dk, dw = (torch.zeros(1,T,HV,K,dtype=dtype) for _ in range(3))
    dg, dgq = torch.zeros_like(g), torch.empty_like(g)
    scores = torch.empty(chunks,HV,BT,BT,dtype=dtype)
    opts = dict(T=T,H=H,HV=HV,K=K,V=V,BT=BT,BK=BK,VF={value_first},VARLEN={packed})
    gated_bwd_dq_dw_scores[(chunks,HV)](q,k,v,do,h,dv,g,cu,ci,dq,dw,scores,dgq,
        SCALE=K**-0.5,USE_DW=use_dw,**opts)
    gated_bwd_dk_dg[(chunks,HV)](q,k,v,h,dh,g,cu,ci,scores,dgq,dk,dg,**opts)
    for actual, ref in zip((dq.view(1,T,H,2,K).sum(3),dk.view(1,T,H,2,K).sum(3),
                            dw if use_dw else None,dg),expected):
        if ref is not None:
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual,ref,rtol=0.02 if dtype == torch.bfloat16 else 1e-4,atol=1.1e-3 if dtype == torch.bfloat16 else 1e-6)
print("GATED_TRITON_FINDINGS:")
"""
    assert probe_findings(script, "GATED_TRITON_FINDINGS:") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
