"""Compact Gemma head parity, including tied gradients and ranks without scored tokens."""

import os
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import gemma4_tiled_ce as ce
from halo.model_loading.liger import gemma4_flce as flce
from tests.cpu.kernels.test_gemma4_tiled import _bf16_interpreter


@pytest.mark.parametrize("arch", [90, 100, 103, 120])
def test_supervised_compile(arch):
    def compile_kernel(fn, *args):
        signature = dict(zip(fn.arg_names, (v if isinstance(v, str) else "constexpr" for v in args), strict=True))
        constants = {k: v for k, v in zip(fn.arg_names, args, strict=True) if not isinstance(v, str)}
        src = ASTSource(fn=fn, signature=signature, constexprs=constants)
        kernel = triton.compile(src, target=GPUTarget("cuda", arch, 32))
        assert kernel.asm["cubin"].startswith(b"\x7fELF") and f".target sm_{arch}" in kernel.asm["ptx"]
        assert kernel.metadata.shared <= (101376 if arch == 120 else 227328)
        print(arch, fn.__name__, kernel.metadata.shared)

    for accuracy, cached in ((True, True), (False, False)):
        peak, winner = "*fp32", "*i32" if accuracy else None
        compile_kernel(
            ce._project_ce,
            "*bf16",
            "*bf16",
            "*i64",
            peak,
            peak,
            winner,
            peak,
            None,
            None,
            "*bf16" if cached else None,
            "i32",
            "i32",
            "i32",
            2816,
            262144,
            30.0,
            False,
            accuracy,
            64,
            128,
            64,
        )
        compile_kernel(
            ce._merge_ce, peak, peak, winner, peak, peak, peak, "*i64" if accuracy else None, 2048, 2048, accuracy
        )
    compile_kernel(
        ce._project_ce,
        "*bf16",
        "*bf16",
        "*i64",
        None,
        None,
        None,
        None,
        "*fp32",
        "*fp32",
        "*bf16",
        "i32",
        "i32",
        "i32",
        2816,
        262144,
        30.0,
        True,
        False,
        64,
        128,
        64,
    )
    compile_kernel(ce._cached_grad, "*bf16", "*i64", "*fp32", "*fp32", "*bf16", "i32", "i32", 262144, 30.0, 1024)


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("supervised", [False, True])
def test_head_warmup_covers_only_used_gradients(supervised, cache):
    with (
        patch.object(ce, "_project_ce") as project,
        patch.object(ce, "_merge_ce"),
        patch.object(ce, "_cached_grad") as cached,
        patch.object(ce, "_linear_grad") as linear,
    ):
        ce.warm_tiled_ce.__wrapped__("meta", 30.0, True, cache, supervised=supervised)
    assert cached.__getitem__.call_count == int(cache)
    assert linear.__getitem__.call_count == (0 if supervised else 2 + 2 * int(cache))
    for call in project.__getitem__.return_value.call_args_list:
        assert call.args[1].shape == (128 if supervised else 8192, 2816)
    assert project.__getitem__.call_count == 2 + int(cache)


def test_supervised_dispatch():
    weight = torch.empty((262144, 2816), device="meta", dtype=torch.bfloat16)
    hidden = SimpleNamespace(is_cuda=True, device="cuda", dtype=weight.dtype, shape=(16384, 2816))
    for capability in ((9, 0), (10, 0), (10, 3), (12, 0), (8, 0)):
        with patch.object(torch.cuda, "get_device_capability", return_value=capability):
            assert flce._tiled_stripe(hidden, weight, False) == (8192 if capability == (9, 0) else 0)
            width = flce._tiled_stripe(hidden, weight, False, True)
            if capability != (8, 0):
                assert width and 262144 % width == 0 and width * 16384 * 2 <= 512 << 20
            else:
                assert width == 0
            assert not flce._tiled_stripe(hidden, weight, True, True)


def _case(labels, *, shifted, count, denominator, accuracy, cache, vocab=384):
    # The same weight receives both the embedding lookup and output projection gradients.
    w = (torch.randn(vocab, 32) * 0.6).bfloat16().requires_grad_()
    tokens = torch.arange(labels.numel()).reshape_as(labels) % 5
    y = labels if shifted else F.pad(labels[..., 1:], (0, 1), value=-100)
    valid = int((y != -100).sum())
    width = 128 if vocab == 384 else 32768

    def run(mode):
        x = F.embedding(tokens, w) * 2
        if mode == "eager":
            logits = ((x @ w.T) / 30.0).tanh() * 30.0
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum")
            loss = loss / (denominator if denominator is not None else max(valid, 1))
            acc = (logits.argmax(-1) == y).sum().float() / max(valid, 1) if accuracy else None
        else:
            counts = Counter()
            settings = {
                "HALO_OPT_GEMMA4_FLCE_CHUNK_ROWS": "3",
            }
            if mode != "chunk":
                settings["HALO_OPT_GEMMA4_SUPERVISED_CE"] = "0"
            with (
                patch.dict(os.environ, settings),
                patch.object(flce, "_tiled_stripe", return_value=width) as dispatch,
                patch.object(torch.cuda, "memory_allocated", return_value=0),
            ):
                loss, acc = flce._compute_gemma4_fused_loss(
                    x,
                    w,
                    None if shifted else labels,
                    labels if shifted else None,
                    softcap=30.0,
                    valid_count=valid if count else None,
                    num_items_in_batch=denominator,
                    return_token_accuracy=accuracy,
                    head_budget=(1 << 28, 1 << 30) if cache else (0, 0),
                    counts=counts,
                )
            if valid:
                assert torch.equal(dispatch.call_args.args[0], x[y != -100])
                assert counts["cached_head" if cache else "recomputed_head"] == 1
            else:
                dispatch.assert_not_called()
            assert counts["supervised_head"] == int(mode == "chunk" and valid > 0)
        if cache:
            retained = torch.autograd.grad(loss * 0.375, (x, w), retain_graph=True)
        dx, dw = torch.autograd.grad(loss * 0.375, (x, w))
        if cache:
            torch.testing.assert_close((dx, dw), retained, rtol=0, atol=0)
        assert dx[y == -100].count_nonzero() == 0
        if not valid:
            assert dw.count_nonzero() == loss == 0
        return loss.detach(), acc, dx, dw

    result = run("chunk")
    for mode in ("stock", "eager"):
        ref = run(mode)
        torch.testing.assert_close(result[0], ref[0], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(result[1], ref[1], atol=0, rtol=0)
        errors = []
        for actual, expected in zip(result[2:], ref[2:], strict=True):
            diff = (actual.float() - expected.float()).norm()
            errors.append(float(diff / expected.float().norm().clamp_min(1e-8)))
        assert max(errors) < 0.005, errors
        print(
            "vocab",
            vocab,
            "valid",
            valid,
            "vs",
            mode,
            "loss abs",
            abs(float(result[0] - ref[0])),
            "dx,dw rel",
            errors,
            flush=True,
        )


def _interpret():
    _bf16_interpreter()
    torch.manual_seed(771)
    mixed = torch.tensor([[0, -100, 7, 8, 383, 2, 3], [-100, 123, 0, 11, -100, -100, -100]])
    _case(mixed, shifted=False, count=True, denominator=torch.tensor(39), accuracy=True, cache=False)
    _case(mixed, shifted=True, count=False, denominator=None, accuracy=False, cache=False)
    _case(mixed, shifted=True, count=True, denominator=13, accuracy=True, cache=True)
    for count in (False, True):
        _case(torch.full_like(mixed, -100), shifted=True, count=count, denominator=19, accuracy=True, cache=False)
    _case(
        torch.tensor([[-100, 262143, -100]]),
        shifted=True,
        count=True,
        denominator=1,
        accuracy=True,
        cache=True,
        vocab=262144,
    )


def test_supervised_interpreter():
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.kernels.test_gemma4_supervised_ce import _interpret; _interpret()"],
        env=dict(os.environ, TRITON_INTERPRET="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""),
        check=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
