"""Compile the BF16 gated backward, packed experts and gradient norm for Hopper without a driver."""

import pytest
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import fused_glu, gated_delta_backward_triton, moe_permute
from halo.trainers.parallelism import grad_clipping


def _compile(kernel, types, constants, **options):
    signature = dict(zip((k for k in kernel.arg_names if k not in constants), types, strict=True))
    source = ASTSource(kernel, {k: signature.get(k, "constexpr") for k in kernel.arg_names}, constants)
    binary = triton.compile(source, target=GPUTarget("cuda", 90, 32), options=options)
    assert ".target sm_90" in binary.asm["ptx"] and binary.asm["cubin"].startswith(b"\x7fELF")
    return binary.asm["ptx"]


@pytest.mark.parametrize(("fused", "length"), [(False, 2048), (True, 64), (True, 1991)])
@pytest.mark.parametrize("value_first", [False, True])
def test_sm90_bf16_gated_backward(fused, value_first, length):
    common = {
        "T": length,
        "H": 16,
        "HV": 32,
        "K": 128,
        "V": 128,
        "BT": 64,
        "BK": 16,
        "VF": value_first,
        "VARLEN": False,
        "Cu": None,
        "Ci": None,
    }
    # The fused rectangular path passes score tiles directly to the key gradient.
    first = dict(common, SCALE=128**-0.5, USE_DW=True)
    first.update(dict.fromkeys(("Scores", "Dgq") if fused else ("Dh", "Dk", "Dg")))
    launches = [(gated_delta_backward_triton.gated_bwd_dq_dw_scores_bf16, first)]
    if not fused:
        launches.append((gated_delta_backward_triton.gated_bwd_dk_dg_bf16, dict(common, LOCAL_TILES=False)))
    for kernel, constants in launches:
        types = [
            "*fp32" if k in {"G", "Dg", "Dgq", "Hp", "Dh"} else "*bf16" for k in kernel.arg_names if k not in constants
        ]
        ptx = _compile(kernel, types, constants, num_warps=2, num_stages=1, enable_fp_fusion=False)
        assert "wgmma" not in ptx.lower()


@pytest.mark.parametrize("backward", [False, True])
def test_sm90_packed_silu(backward):
    _, tile = fused_glu._glu_launch(1, 512)
    constants = dict(tile, ACTIVATION=fused_glu._SILU, CLAMP_ACTIVATED=False, UP_PLUS_ONE=False)
    kernel = fused_glu._glu_bwd_kernel if backward else fused_glu._glu_fwd_kernel
    pointers = 5 if backward else 3
    _compile(kernel, ["*bf16"] * pointers + ["i32"] * (pointers + 1) + ["fp32"] * 2, constants)


@pytest.mark.parametrize("weight", [None, "*bf16", "*fp32"])
def test_sm90_gather_reduce(weight):
    types = ["*bf16", weight or "*bf16", "*i64", "*bf16", "i32", "i32"]
    constants = {"TOP_K": 8, "HAS_WEIGHT": weight is not None, "BLOCK_H": moe_permute._BLOCK_H}
    _compile(moe_permute._gather_reduce_kernel, types, constants)


@pytest.mark.parametrize("weight", ["*bf16", "*fp32"])
def test_sm90_unpermute_backward(weight):
    types = ["*bf16", "*bf16", weight, "*i64", "*bf16", "*fp32"] + ["i32"] * 3
    _compile(moe_permute._weighted_unpermute_bwd_kernel, types, {"BLOCK_H": moe_permute._BLOCK_H})


@pytest.mark.parametrize("dtype", ["*bf16", "*fp32"])
def test_sm90_expert_grad_norm(dtype):
    constants = {
        "TABLE_SIZE": grad_clipping._NORM_MAX_TENSORS,
        "BLOCK_SIZE": grad_clipping._NORM_BLOCK_SIZE,
        "BLOCKS_PER_PROG": grad_clipping._NORM_BLOCKS_PER_PROG,
    }
    _compile(grad_clipping._mt_norm_sq_kernel, [dtype, "*i64", "i32", "*fp32"], constants, num_warps=8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
