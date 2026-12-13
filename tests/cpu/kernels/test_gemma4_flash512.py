"""Grouped-query attention on the Triton interpreter against PyTorch CPU SDPA."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import gemma4_flash512 as flash
from halo.models.attention import sdpa_flex_sliding as sliding
from tests.cpu.kernels.test_gemma4_tiled import _bf16_interpreter


@pytest.mark.parametrize("arch", [90, 100, 103, 120])
def test_flash512_compile(arch):
    def compile_kernel(fn, operands, constants, warps, stages=1):
        args = dict(zip(fn.arg_names, [*operands, *constants], strict=True))
        sig = {k: v if isinstance(v, str) else "constexpr" for k, v in args.items()}
        const = {k: v for k, v in args.items() if not isinstance(v, str)}
        attrs = {(i,): [["tt.divisibility", 16]] for i, ty in enumerate(sig.values()) if ty.startswith("*")}
        source = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
        obj = triton.compile(
            source, target=GPUTarget("cuda", arch, 32), options={"num_warps": warps, "num_stages": stages}
        )
        assert obj.asm["cubin"].startswith(b"\x7fELF") and f".target sm_{arch}" in obj.asm["ptx"]
        assert obj.metadata.shared <= (101376 if arch == 120 else 227328)

    bf, fp = "*bf16", "*fp32"
    for packed in (False, True):
        off = "*i32" if packed else None
        m, n, w = flash._FWD
        compile_kernel(flash._forward, (bf, bf, bf, bf, fp, fp, off, "i32", "fp32"), (16, 8, packed, m, n), w)
        for kv, correction, (m, n, w) in flash._backward_tiles(arch == 120):
            compile_kernel(
                flash._backward,
                (bf, bf, bf, bf, fp, fp, fp, bf, bf, off, off, "i32", "fp32"),
                (16, 8, packed, kv, correction, m, n),
                w,
            )


def _reference(q, k, v, lengths, scale):
    group = q.size(1) // k.size(1)
    chunks = []
    for qi, ki, vi in zip(*(x.split(lengths, 2) for x in (q, k, v)), strict=True):
        chunks.append(
            F.scaled_dot_product_attention(
                qi,
                ki.repeat_interleave(group, 1),
                vi.repeat_interleave(group, 1),
                is_causal=True,
                scale=scale,
            )
        )
    return torch.cat(chunks, 2).transpose(1, 2)


def _compare(seq, packed, heads=2, kv=1, batch=1, scale=1.0):
    torch.manual_seed(1963 + seq)
    q = torch.randn(batch, heads, seq, 512).bfloat16()
    k = (torch.randn(batch, kv, seq, 512) / 16).bfloat16()
    v = torch.randn_like(k)
    lengths = [1, seq // 2 + 3, 1, seq - seq // 2 - 5] if packed else [seq]
    offsets = torch.tensor([0, *(lengths * batch)]).cumsum(0, dtype=torch.int32) if packed else None
    grad = torch.randn_like(q).transpose(1, 2)
    inputs = tuple(x.requires_grad_() for x in (q, k, v))
    out = flash.flash512_attention(*inputs, offsets, scale)
    for stat in out.grad_fn.saved_tensors[3:5]:
        assert stat.shape == (batch, seq, heads) and stat.dtype == torch.float32
        assert torch.isfinite(stat).all()
    actual = (out.detach(), *torch.autograd.grad(out, inputs, grad))
    for dtype in (torch.float32, torch.bfloat16):
        refs = tuple(x.detach().to(dtype).requires_grad_() for x in inputs)
        ref = _reference(*refs, lengths, scale)
        expected = (ref.detach(), *torch.autograd.grad(ref, refs, grad.to(dtype)))
        rel, peak = [], []
        for a, b in zip(actual, expected, strict=True):
            diff = a.float() - b.float()
            rel.append(float(diff.norm() / b.float().norm().clamp_min(1e-8)))
            peak.append(float(diff.abs().max()))
        print(
            json.dumps(
                {
                    "seq": seq,
                    "packed": packed,
                    "batch": batch,
                    "heads": heads,
                    "kv": kv,
                    "scale": scale,
                    "reference": str(dtype),
                    "fwd_tile": flash._FWD,
                    "rel_l2": rel,
                    "max_abs": peak,
                }
            ),
            flush=True,
        )
        assert all(x < 0.01 for x in rel), rel


def _check_score_gradient():
    # The last query has equal logits. The two values differ by one BF16 ULP,
    # so their mean rounds to 1. Using that rounded output in backward gives
    # delta=512 instead of (512+516)/2=514 and erases the query gradient.
    q = torch.zeros(1, 1, 2, 512, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    v = torch.ones_like(q)
    q[0, 0, 1, 0] = 1
    k[0, 0, 0, 1:] = 1
    v[0, 0, 1] += 1 / 128
    inputs = tuple(t.requires_grad_() for t in (q, k, v))
    ref = sliding._matmul_global_attention(*inputs, None, 1.0, True)
    out = flash.flash512_attention(*inputs, None, 1.0)
    expected = torch.autograd.grad(ref[:, -1].sum(), inputs)
    actual = torch.autograd.grad(out[:, -1].sum(), inputs)
    assert (expected[0][0, 0, 1, 1:] == -1).all()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _check_normalized_weights():
    # The value matmul must round normalized weights, even within a single tile.
    q = torch.zeros(1, 1, 4, 512, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    q[..., 0] = 1
    k[:, :, 1:, 0] = -0.4921875
    v = torch.ones_like(k)
    out = flash.flash512_attention(q, k, v, None, 1.0)
    ref = sliding._matmul_global_attention(q, k, v, None, 1.0, True)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def _interpret():
    _bf16_interpreter()
    _check_score_gradient()
    _check_normalized_weights()
    _compare(128, False, heads=16, kv=2)
    _compare(131, True, heads=4, kv=2, batch=2, scale=0.75)
    with patch.object(flash, "_backward_tiles", return_value=flash._backward_tiles(True)):
        _compare(128, True)
    # Two different transformations share one projection. Check the combined leaf gradient.
    x = torch.randn(1, 1, 39, 512, dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn_like(x)
    grad = torch.randn_like(x).transpose(1, 2)
    result = flash.flash512_attention(q, x * 0.0625, x, None, 1.0)
    ref = _reference(q.float(), x.float() * 0.0625, x.float(), [39], 1.0)
    dx = torch.autograd.grad(result, x, grad)[0].float()
    expected = torch.autograd.grad(ref, x, grad.float())[0].float()
    assert (dx - expected).norm() < 0.01 * expected.norm()


def test_flash512_interpreter():
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.kernels.test_gemma4_flash512 import _interpret; _interpret()"],
        env=dict(os.environ, TRITON_INTERPRET="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""),
        check=True,
    )


@pytest.mark.parametrize("recompute", [False, True])
def test_gemma_global_matches_fp32_softmax_backward(monkeypatch, recompute):
    # Exercise both sides of the checkpoint threshold with the same grouped heads.
    module = SimpleNamespace(is_causal=True, config=SimpleNamespace(model_type="gemma4_text"))
    gen = torch.Generator().manual_seed(87)
    q = torch.randn(1, 4, 19, 512, generator=gen).bfloat16()
    k = torch.randn(1, 2, 19, 512, generator=gen).bfloat16()
    v = torch.randn(1, 2, 19, 512, generator=gen).bfloat16()
    inputs = tuple(t.requires_grad_() for t in (q, k, v))
    # Stock uses an FP32 score product and a BF16 value product, including BF16 dP.
    scores = q.reshape(2, 38, 512).float() @ k.reshape(2, 19, 512).float().transpose(1, 2)
    blocked = torch.ones(19, 19, dtype=torch.bool).triu_(1)
    probs = scores.view(2, 2, 19, 19).masked_fill(blocked, -torch.inf).softmax(-1)
    ref = (probs.bfloat16().view(1, 2, 38, 19) @ v).view_as(q).transpose(1, 2)
    grad = torch.randn(ref.shape, generator=gen).bfloat16()
    ds, dv = torch.autograd.grad(ref, (scores, v), grad)
    # The score matmul rounds dS before both products.
    dq = ds.bfloat16() @ k.view(2, 19, 512)
    dk = ds.bfloat16().transpose(1, 2) @ q.view(2, 38, 512)
    expected = (dq.view_as(q), dk.view_as(k), dv)
    if recompute:
        monkeypatch.setattr(sliding, "_GEMMA4_FP32_PROB_RETAIN_MAX_SCORES", 0)
    with (
        patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(sliding, "bmm_fp32", side_effect=lambda a, b: torch.bmm(a.float(), b.float())) as product,
        patch.object(sliding, "flash512_attention", side_effect=AssertionError("unexpected tiled softmax")),
        patch.object(sliding, "fused_fp32_score_masked_softmax", side_effect=AssertionError("rounded softmax")),
    ):
        out, _ = sliding.flex_sliding_attention(module, *inputs, None, scaling=1.0)
        actual = torch.autograd.grad(out, inputs, grad)
    assert product.call_count == 1 + int(recompute)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_dispatch_only_for_validated_causal_masks(monkeypatch):
    monkeypatch.delenv("HALO_OPT_GEMMA4_FLASH512", raising=False)
    module = SimpleNamespace(is_causal=True, config=SimpleNamespace(model_type="gemma4_text"))
    q = torch.zeros(1, 2, 8, 512, dtype=torch.bfloat16)
    k = q[:, :1]
    docs = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2])
    mask = (docs[:, None] == docs).tril()[None, None]
    hole = mask.clone()
    hole[..., 2, 1] = False
    with (
        patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(sliding, "_HAS_TRITON", False),
        patch.object(sliding, "_FP32_SOFTMAX_MAX_SCORES", 0),
        patch.object(sliding, "flash512_attention") as run,
        patch.object(sliding, "_matmul_global_attention") as fallback,
    ):
        sliding.flex_sliding_attention(module, q, k, k, mask, scaling=1.0)
        assert run.call_args.args[3].tolist() == [0, 3, 5, 8]
        assert run.call_args.args[4] == 1.0
        sliding.flex_sliding_attention(module, q, k, k, None)
        assert run.call_args.args[3] is None
        sliding.flex_sliding_attention(module, q, k, k, hole)
        sliding.flex_sliding_attention(module, q, k, k, None, is_causal=False)
        sliding.flex_sliding_attention(module, q.half(), k.half(), k.half(), None)
        with patch.dict(os.environ, HALO_OPT_GEMMA4_FLASH512="0"):
            sliding.flex_sliding_attention(module, q, k, k, None)
        assert run.call_count == 2 and fallback.call_count == 4


def test_fp32_prob_retention_thresholds_and_env_override(monkeypatch):
    module = SimpleNamespace(is_causal=True, config=SimpleNamespace(model_type="gemma4_text"))
    monkeypatch.delenv("HALO_OPT_GEMMA_FLASH512_ENABLE", raising=False)
    monkeypatch.delenv("HALO_OPT_GEMMA4_RETAIN_FP32_PROBS", raising=False)

    # Verify boundary behavior at 128M (kept) vs 256M (checkpointed) and env=0 rollback (64M checkpointed).
    def _calls_checkpoint(seq, scores_override, *, env_retain=None):
        if env_retain is None:
            monkeypatch.delenv("HALO_OPT_GEMMA4_RETAIN_FP32_PROBS", raising=False)
        else:
            monkeypatch.setenv("HALO_OPT_GEMMA4_RETAIN_FP32_PROBS", env_retain)
        q = torch.zeros(1, 1, 4, 512, dtype=torch.bfloat16, requires_grad=True)
        # Scale down both thresholds proportionally to test exact boundary logic on CPU without huge tensors.
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            patch.object(torch.Tensor, "is_cuda", True),
            patch.object(sliding, "_GEMMA4_FP32_PROB_RETAIN_MAX_SCORES", 16),
            patch.object(sliding, "_FUSED_SOFTMAX_MIN_SCORES", 8),
            patch.object(sliding, "_FP32_SOFTMAX_MAX_SCORES", 64),
            patch.object(sliding, "_matmul_global_attention", return_value=q) as direct,
            patch.object(sliding, "checkpoint", return_value=q) as ckpt,
        ):
            if scores_override == "above_retain":
                q = torch.zeros(1, 2, 4, 512, dtype=torch.bfloat16, requires_grad=True)  # 32 scores > 16
            elif scores_override == "at_retain":
                q = torch.zeros(1, 1, 4, 512, dtype=torch.bfloat16, requires_grad=True)  # 16 scores == 16
            elif scores_override == "below_fused":
                q = torch.zeros(1, 1, 2, 512, dtype=torch.bfloat16, requires_grad=True)  # 4 scores < 8
            sliding.flex_sliding_attention(module, q, q, q, None, scaling=1.0)
            return ckpt.call_count, direct.call_count

    assert _calls_checkpoint(4, "at_retain") == (0, 1)
    assert _calls_checkpoint(4, "above_retain") == (1, 0)
    assert _calls_checkpoint(4, "at_retain", env_retain="0") == (1, 0)
    assert _calls_checkpoint(2, "below_fused", env_retain="0") == (0, 1)
    # Real-scale sanity: 1024x4 (64M), 2048x1 (64M), 2048x2 (128M) <= max; 4096x1 (256M) > max; 8192x1 > full_scores.
    for b, s, expect_full, expect_retain in (
        (1, 1024, True, True),
        (4, 1024, True, True),
        (1, 2048, True, True),
        (2, 2048, True, True),
        (1, 4096, True, False),
        (1, 8192, False, False),
        (1, 16384, False, False),
        (1, 32768, False, False),
    ):
        sc = b * 16 * s * s
        assert sliding._gemma4_full_scores(module, 512, torch.bfloat16, sc) is expect_full
        assert (expect_full and sc <= sliding._GEMMA4_FP32_PROB_RETAIN_MAX_SCORES and s <= 8192) is expect_retain


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
