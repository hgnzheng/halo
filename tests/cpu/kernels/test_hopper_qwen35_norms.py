"""CPU interpreter and offline Hopper compilation checks for the fused norms."""

from functools import wraps
from types import SimpleNamespace

import fla.ops.gated_delta_rule.chunk as gdc
import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.models.gated_delta_recompute import (
    _paired_l2norm_bwd_kernel,
    _paired_l2norm_fwd_kernel,
    _qwen35_rmsnorm_bwd_dx_kernel,
    _qwen35_rmsnorm_fwd_kernel,
    patch_gdn_recompute_handoff,
    qwen35_native_rmsnorm_forward,
    qwen35_rmsnorm_forward,
)
from tests.common.repo import probe_findings


@pytest.mark.parametrize(
    "kernel, constants",
    [
        (_paired_l2norm_fwd_kernel, {"q_width": 128, "k_width": 128, "q_bd": 128, "k_bd": 128, "bt": 16}),
        (_paired_l2norm_bwd_kernel, {"q_width": 128, "k_width": 128, "q_bd": 128, "k_bd": 128, "bt": 16}),
        (_qwen35_rmsnorm_fwd_kernel, {"width": 2048, "bd": 2048, "bm": 4}),
        (_qwen35_rmsnorm_bwd_dx_kernel, {"width": 2048, "bd": 2048, "bm": 4}),
    ],
    ids=["paired-fwd", "paired-bwd", "rms-fwd", "rms-bwd"],
)
def test_norm_kernels_compile_offline_for_hopper(kernel, constants):
    signature = {}
    for name in kernel.arg_names:
        if name in constants:
            signature[name] = "constexpr"
        elif name.endswith("rows"):
            signature[name] = "i32"
        elif name == "eps":
            signature[name] = "fp32"
        elif name in ("q_rstd", "k_rstd", "r", "dw_partial", "w"):
            signature[name] = "*fp32"
        else:
            signature[name] = "*bf16"
    module = triton.compile(
        ASTSource(kernel, signature, constants),
        target=GPUTarget("cuda", 90, 32),
        options={"enable_fp_fusion": kernel in (_paired_l2norm_fwd_kernel, _paired_l2norm_bwd_kernel)},
    )
    assert module.asm["ptx"]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_paired_l2norm_unequal_heads_and_strided_inputs(dtype):
    script = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.models.gated_delta_recompute import _paired_l2norm_bwd, _paired_l2norm_fwd

torch.manual_seed(14)
dtype = torch.{dtype}
q = torch.randn(2, 3, 5, 13, dtype=dtype).transpose(1, 2)
k = torch.randn(2, 1, 5, 13, dtype=dtype).transpose(1, 2)
dq = torch.randn(2, 3, 5, 13, dtype=dtype).transpose(1, 2)
dk = torch.randn(2, 1, 5, 26, dtype=dtype).transpose(1, 2)[..., ::2]
q[0, 0, 0].zero_()
q_out, q_rstd, k_out, k_rstd = _paired_l2norm_fwd(q, k)
dq_out, dk_out = _paired_l2norm_bwd(q_out, q_rstd, k_out, k_rstd, dq, dk)
for x, dy, y, r, dx in ((q, dq, q_out, q_rstd, dq_out), (k, dk, k_out, k_rstd, dk_out)):
    ref_r = 1.0 / (x.float().square().sum(-1) + 1e-6).sqrt()
    ref_y = (x.float() * ref_r[..., None]).to(dtype)
    r_expanded = ref_r[..., None]
    y_fp32 = y.float()
    ref_dx = dy.float() * r_expanded - (dy.float() * y_fp32).sum(-1, keepdim=True) * y_fp32 * r_expanded
    # The interpreter's BF16 store can round by one ULP differently from Torch.
    rtol = torch.finfo(dtype).eps if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(r, ref_r, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(y, ref_y, rtol=rtol, atol=1e-6)
    torch.testing.assert_close(dx, ref_dx.to(dtype), rtol=rtol, atol=1e-6)
print("QWEN_NORM_FINDINGS:")
"""
    assert probe_findings(script, "QWEN_NORM_FINDINGS:") == []


@pytest.mark.parametrize(
    "dtype, weight_dtype, shape",
    [
        ("float32", "float32", (2, 3, 5, 37)),
        ("bfloat16", "float32", (2, 3, 5, 256)),
        ("float16", "bfloat16", (2, 3, 5, 2048)),
        ("float32", "float32", (1, 37, 113, 17)),
    ],
)
def test_qwen35_triton_rmsnorm_matches_native_autograd(dtype, weight_dtype, shape):
    script = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from types import SimpleNamespace
from halo.models.gated_delta_recompute import _Qwen35ZeroCenteredRMSNormFn, qwen35_native_rmsnorm_forward

torch.manual_seed(9)
dtype, weight_dtype = torch.{dtype}, torch.{weight_dtype}
x = torch.randn({shape}, dtype=dtype).transpose(1, 2).requires_grad_()
w = (torch.randn({shape[-1] * 2}) * 0.15).to(weight_dtype)[::2].requires_grad_()
dy = torch.randn({shape}, dtype=dtype).transpose(1, 2)
eps = 1e-6
actual = _Qwen35ZeroCenteredRMSNormFn.apply(x, w, eps)
expected = qwen35_native_rmsnorm_forward(SimpleNamespace(weight=w, eps=eps), x)
torch.testing.assert_close(actual, expected, rtol=1.1 * torch.finfo(dtype).eps, atol=1e-6)
dx, dw = torch.autograd.grad(actual, (x, w), dy)
dx_ref, dw_ref = torch.autograd.grad(expected, (x, w), dy)
torch.testing.assert_close(dx, dx_ref, rtol=1.1 * torch.finfo(dtype).eps, atol=2e-6)
torch.testing.assert_close(dw, dw_ref, rtol=1.1 * torch.finfo(weight_dtype).eps + 2e-5, atol=1e-5)
replay = _Qwen35ZeroCenteredRMSNormFn.apply(x, w, eps)
for result, ref in zip(torch.autograd.grad(replay, (x, w), dy), (dx, dw), strict=True):
    torch.testing.assert_close(result, ref, rtol=0, atol=0)
print("QWEN_NORM_FINDINGS:")
"""
    assert probe_findings(script, "QWEN_NORM_FINDINGS:") == []


@pytest.mark.parametrize("direct", [True, False])
def test_gdn_non_handoff_decorators(monkeypatch, direct):
    calls = []

    def count(label):
        def decorate(fn):
            @wraps(fn)
            def call(*args, **kwargs):
                calls.append(label)
                return fn(*args, **kwargs)

            return call

        return decorate

    guard, autocast_fwd, autocast_bwd = map(count, ("guard", "autocast_fwd", "autocast_bwd"))

    class Chunk:
        @staticmethod
        @guard
        @autocast_fwd
        def forward(ctx, q, *args):
            calls.append("forward")
            return q

        @staticmethod
        @guard
        @autocast_bwd
        def backward(ctx, do, dht):
            calls.append("backward")
            return do

    monkeypatch.setattr(gdc, "ChunkGatedDeltaRuleFunction", Chunk)
    monkeypatch.setattr(gdc, "input_guard", guard)
    monkeypatch.setattr(gdc, "autocast_custom_fwd", autocast_fwd)
    monkeypatch.setattr(gdc, "autocast_custom_bwd", autocast_bwd)
    monkeypatch.setenv("HALO_OPT_GDN_RECOMPUTE_HANDOFF", "1")
    monkeypatch.setenv("HALO_OPT_GDN_HANDOFF_DISPATCH", str(int(direct)))
    assert patch_gdn_recompute_handoff()

    ctx = SimpleNamespace(needs_input_grad=(True,))
    x = torch.randn(2, 3).t()
    assert Chunk.forward(ctx, x, None, None, None, None, 1.0, None, False) is x
    assert Chunk.backward(ctx, x, None) is x
    repeats = 1 if direct else 2
    assert calls == (
        ["guard", "autocast_fwd"] * repeats + ["forward"] + ["guard", "autocast_bwd"] * repeats + ["backward"]
    )


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_qwen35_rmsnorm_dispatch_keeps_native_cpu_fallback(monkeypatch, enabled):
    monkeypatch.setenv("HALO_OPT_QWEN35_TRITON_RMSNORM", enabled)
    norm = SimpleNamespace(weight=torch.randn(7, requires_grad=True), eps=1e-6)
    x = torch.randn(2, 4, 3, 7, dtype=torch.bfloat16).transpose(1, 2).requires_grad_()
    native = qwen35_native_rmsnorm_forward(norm, x)
    actual = qwen35_rmsnorm_forward(norm, x)
    torch.testing.assert_close(actual, native, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    expected_grads = torch.autograd.grad(native, (x, norm.weight), grad)
    for result, reference in zip(torch.autograd.grad(actual, (x, norm.weight), grad), expected_grads, strict=True):
        torch.testing.assert_close(result, reference, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
