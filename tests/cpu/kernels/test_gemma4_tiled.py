"""CPU checks for Gemma full-vocabulary loss, decoder residuals and expert transport."""

import os
import subprocess
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import triton
import triton.language as tl
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4 import modeling_gemma4 as gm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

from halo.distributed.expert_parallel.deepep import dispatcher as ep
from halo.distributed.expert_parallel.moe_layer import backward_overlap as block
from halo.kernels import fused_glu, moe_route_sort
from halo.kernels import gemma4_residual as res
from halo.kernels import gemma4_tiled_ce as ce
from halo.model_loading.liger import gemma4_decoder as dec
from halo.model_loading.liger import gemma4_flce as flce
from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func
from tests.common.ep_stubs import LoopbackBackend
from tests.common.models import TINY_GEMMA4_MOE_CONFIG


def _compile(fn, types, *values):
    params = types.split()
    names = fn.arg_names
    constants = dict(zip(names[len(params) :], values, strict=True))
    sig = dict(zip(names, params + ["constexpr"] * len(values), strict=True))
    src = ASTSource(fn=fn, signature=sig, constexprs=constants)
    kernel = triton.compile(src, target=GPUTarget("cuda", 90, 32))
    assert kernel.asm["cubin"].startswith(b"\x7fELF") and ".target sm_90" in kernel.asm["ptx"]
    assert kernel.metadata.shared <= 227328


@pytest.mark.parametrize(("grad", "accuracy"), [(True, False), (False, True), (False, False)])
@pytest.mark.parametrize("cap", [0.0, 30.0])
def test_projection_sm90(grad, cap, accuracy):
    _compile(
        ce._project_ce,
        "*bf16 *bf16 *i64 *fp32 *fp32 *i32 *fp32 *fp32 *fp32 *bf16 i32 i32 i32",
        2816,
        262144,
        cap,
        grad,
        accuracy,
        64,
        128,
        64,
    )


@pytest.mark.parametrize("cache", [True, False])
def test_forward_optional_storage_sm90(cache):
    fn = ce._project_ce
    types = ["*bf16", "*bf16", "*i64", "*fp32", "*fp32", "constexpr", "*fp32", "constexpr", "constexpr"]
    types += ["*bf16" if cache else "constexpr", "i32", "i32", "i32"] + ["constexpr"] * 8
    sig = dict(zip(fn.arg_names, types, strict=True))
    constants = {
        "Winner": None, "Lse": None, "Scale": None, "H": 2816, "V": 262144, "CAP": 30.0,
        "GRAD": False, "ACCURACY": False, "M": 64, "N": 128, "K": 64,
    }
    if not cache:
        constants["Dz"] = None
    src = ASTSource(fn=fn, signature=sig, constexprs=constants)
    kernel = triton.compile(src, target=GPUTarget("cuda", 90, 32))
    assert kernel.asm["cubin"].startswith(b"\x7fELF") and ".target sm_90" in kernel.asm["ptx"]


@pytest.mark.parametrize("dw", [True, False])
def test_grad_sm90(dw):
    _compile(ce._linear_grad, "*bf16 *bf16 " + ("*bf16" if dw else "*fp32") + " i32", 2816, 32768, dw, 64, 128, 64)
    _compile(ce._cached_grad, "*bf16 *i64 *fp32 *fp32 *bf16 i32 i32", 262144, 30.0 if dw else 0.0, 1024)
    _compile(ce._linear_grad, "*bf16 *bf16 " + ("*bf16" if dw else "*fp32") + " i32", 2816, 8192, dw, 64, 128, 64)
    _compile(ce._merge_ce, "*fp32 *fp32 *i32 *fp32 *fp32 *fp32 *i64", 2048, 2048, dw)


@pytest.mark.parametrize("pair", [True, False])
@pytest.mark.parametrize("back", [True, False])
def test_residual_sm90(pair, back):
    _compile(res._residual, "*bf16 " * 12 + "*fp32 i32 fp32", 2816, 4096, pair, back)
    _compile(res._residual, "*bf16 " * 6 + "*fp32 " + "*bf16 " * 5 + "*fp32 i32 fp32", 2816, 4096, pair, back)
    _compile(ce._linear_grad, "*bf16 *bf16 " + ("*bf16" if back else "*fp32") + " i32", 2816, 256, back, 64, 128, 64)
    _compile(res._gate, "*bf16 " * 7 + "i32", 2816, 256, back, 64, 64, 64)


def _bf16_interpreter():
    """Triton 3.6 uses raw uint16 in numpy.matmul and truncates BF16 casts. Emulate those primitives only."""
    original = InterpreterBuilder.cast_impl

    def cast(self, src, dtype):
        if src.dtype.scalar == tl.float32 and dtype.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return TensorHandle(bits, tl.bfloat16)
        return original(self, src, dtype)

    def dot(self, a, b, d, *args):
        def decode(t):
            assert t.dtype == tl.bfloat16
            return torch.from_numpy(t.data).view(torch.bfloat16).float().numpy()

        return TensorHandle(decode(a) @ decode(b) + d.data, d.dtype.scalar)

    def tanh(x):
        return tl.tensor(TensorHandle(np.tanh(x.handle.data), tl.float32), x.type)

    InterpreterBuilder.cast_impl = cast
    InterpreterBuilder.create_dot = dot
    ce.tanh = res.tanh = tanh


def _rand(*shape, scale=1.0):
    return (torch.randn(shape) * scale).bfloat16().requires_grad_()


def _compare(a, b, inputs):
    def error(x, y):
        x, y = x.detach().float(), y.detach().float()
        return float((x - y).norm() / y.norm().clamp_min(1e-8))

    if a.ndim == 0:
        torch.testing.assert_close(a, b, atol=2.0e-6, rtol=2.0e-6)
    grad = torch.randn_like(a) if a.ndim else torch.tensor(0.375)
    ga = torch.autograd.grad(a, inputs, grad)
    gb = torch.autograd.grad(b, inputs, grad)
    errors = [error(x, y) for x, y in zip((a, *ga), (b, *gb), strict=True)]
    assert max(errors) < 0.005 and all(np.isfinite(errors)), errors
    return errors


def _check_loss(cap, mean, vocab=384, h=80, rows=17, width=128):
    x = _rand(rows, h)
    w = _rand(vocab, h, scale=0.4)
    y = torch.linspace(0, vocab - 1, rows).long()
    z = x @ w.T
    if cap:
        z = (z / cap).tanh() * cap
    loss = torch.nn.functional.cross_entropy(z.float(), y, reduction="mean" if mean else "sum")
    a, acc = ce.TiledLinearCE.apply(x, w, y, cap, mean, True, width)
    assert acc == (z.argmax(1) == y).float().mean()
    cached, cached_acc = ce.TiledLinearCE.apply(x, w, y, cap, mean, True, width, True)
    assert cached_acc == acc and cached == a
    scale = torch.tensor(0.375)
    kept = torch.autograd.grad(cached, (x, w), scale, retain_graph=True)
    dx, dw = torch.autograd.grad(cached, (x, w), scale)
    torch.testing.assert_close(kept, (dx, dw), rtol=0, atol=0)
    ref = torch.autograd.grad(a, (x, w), scale, retain_graph=True)
    torch.testing.assert_close((dx, dw), ref, rtol=0, atol=0)
    return _compare(a, loss, (x, w))


def _check_residual(pair):
    def norm(x, w):
        f = x.float()
        return (f * (f.square().mean(-1, keepdim=True) + 1.0e-6).pow(-0.5) * w.float()).bfloat16()

    a, b, skip = (_rand(5, 2816) for _ in range(3))
    wa, wb, w = (_rand(2816) for _ in range(3))
    scale = torch.tensor([0.75], dtype=torch.bfloat16)
    if not pair:
        b = wa = wb = None
    y = res.GemmaResidual.apply(a, b, skip, wa, wb, w, scale, 1.0e-6)
    x = norm(a, wa) + norm(b, wb) if pair else a
    ref = (skip + norm(x, w)) * scale
    return _compare(y, ref, tuple(v for v in (a, b, skip, wa, wb, w) if v is not None))


def _check_gate():
    x, w, emb = _rand(2, 5, 160), _rand(72, 160, scale=0.08), _rand(2, 5, 3, 72)[:, :, 1]
    y = res.GemmaInputGate.apply(x, w, emb)
    ref = torch.nn.functional.gelu(x @ w.T, approximate="tanh") * emb
    return _compare(y, ref, (x, w, emb))


def _interpret():
    _bf16_interpreter()
    _check_compaction()
    _check_decoder()
    _check_expert_retention()
    for seed in range(5):
        torch.manual_seed(seed)
        print(
            seed,
            "capped",
            _check_loss(30.0, True),
            "plain",
            _check_loss(None, False),
            "dual",
            _check_residual(True),
            "single",
            _check_residual(False),
            "gate",
            _check_gate(),
            flush=True,
        )


def test_interpreter():
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.kernels.test_gemma4_tiled import _interpret; _interpret()"],
        env=dict(os.environ, TRITON_INTERPRET="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""),
        check=True,
    )


def _check_decoder():
    torch.manual_seed(17)
    for p in (0, 16):
        cfg = gm.Gemma4TextConfig(**{**TINY_GEMMA4_MOE_CONFIG, "hidden_size_per_layer_input": p})
        cfg._attn_implementation = "eager"
        model = gm.Gemma4ForCausalLM(cfg).bfloat16().train()
        ids = torch.randint(0, 128, (1, 5))

        def run(model, ids):
            model.zero_grad(set_to_none=True)
            y = model(ids, use_cache=False).logits
            y.float().square().mean().backward()
            return y.detach(), {n: t.grad for n, t in model.named_parameters() if t.grad is not None}

        reference, grads = run(model, ids)
        with (
            patch.object(gm.Gemma4TextDecoderLayer, "forward", gm.Gemma4TextDecoderLayer.forward),
            patch.object(dec, "_eligible", return_value=True),
        ):
            dec._patch_decoder(gm.Gemma4TextDecoderLayer)
            for enabled in (False, True):
                for layer in model.model.layers:
                    layer.gradient_checkpointing = enabled
                    layer._gradient_checkpointing_func = scoped_checkpoint_func(
                        partial(checkpoint, use_reentrant=False)
                    )
                actual, found = run(model, ids)
                assert torch.equal(reference, actual) and grads.keys() == found.keys()
                for name, g in grads.items():
                    torch.testing.assert_close(g, found[name], rtol=0, atol=0, msg=name)


def _check_expert_retention():
    torch.manual_seed(33)
    x = _rand(5, 64)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [1, 0]])
    weights = torch.randn(5, 2, requires_grad=True)
    up, down = _rand(2, 64, 64), _rand(2, 32, 64)
    log = []
    dispatcher = object.__new__(ep.DeepEPDispatcher)
    dispatcher._noop = dispatcher._live = False
    dispatcher.num_experts = 2
    backend = LoopbackBackend(dispatcher, log)
    backend.dispatch_backward_async = lambda *args: (*backend.dispatch_backward(*args), Mock())
    dispatcher.backend = backend
    owner = SimpleNamespace(
        training=True,
        dispatcher=dispatcher,
        experts_per_rank=2,
        _require_recv_counts=lambda counts: counts,
        _fused_glu_mul=fused_glu.GluCombine.gelu_tanh(),
    )

    def mm(ctx, a, w, ends, *, dgrad=False):
        assert ends.tolist() == [5, 10]
        return torch.bmm(a.view(2, 5, -1), w.mT if dgrad else w).flatten(0, 1)

    def dw(ctx, a, g, ends):
        return torch.bmm(a.view(2, 5, -1).mT, g.view(2, 5, -1))

    def fn(x, ids, weights, up, down):
        return block.GemmaExpertBlock.apply(x, ids, weights, up, down, owner)

    inputs = x, ids, weights, up, down
    ref = None
    with (
        patch.object(ep, "deep_ep", return_value=SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(moe_route_sort, "_BLOCK_SLOTS", 16),
        patch.object(moe_route_sort, "_LANE_BITS", 4),
        patch.object(moe_route_sort, "_SCAN_TILE", 16),
        patch.object(block, "_project", mm),
        patch.object(block, "_wgrad", dw),
        patch.object(fused_glu, "tanh", res.tanh),
        patch.object(fused_glu, "_GELU_SQRT_2_OVER_PI", 0.7978845608028654),
        patch.object(fused_glu, "_GELU_TANH_COEFF", 0.044715),
    ):
        for keep, act in ((True, False), (True, True), (False, False)):
            for replay in (False, True):
                log.clear()
                with patch.object(block, "plan_retention", return_value=(keep, act, None)) as admission:
                    out = (
                        scoped_checkpoint_func(checkpoint)(fn, *inputs, use_reentrant=False) if replay else fn(*inputs)
                    )
                    result = (out.detach(), *torch.autograd.grad(out.sum(), (x, weights, up, down)))
                    assert admission.call_count == 1
                    assert [op for op, _, _ in log] == [
                        "dispatch_forward",
                        "combine_forward",
                        "combine_backward",
                        "dispatch_backward",
                    ]
                    if ref is None:
                        ref = result
                    for actual, expected in zip(result, ref, strict=True):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    dispatcher.destroy(free_buffer=False)


def _check_compaction():
    torch.manual_seed(4)
    x = _rand(2, 4, 32)
    w = _rand(256, 32)
    labels = torch.tensor([[3, -100, 4, 255], [11, 12, -100, 0]])
    shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:]
    logits = ((x @ w.T) / 30).tanh() * 30
    for shift in (None, shifted):
        with patch.object(flce, "_tiled_stripe", return_value=128):
            loss, acc = flce._compute_gemma4_fused_loss(
                x, w, labels, shift, softcap=30.0, valid_count=4, num_items_in_batch=13, return_token_accuracy=False
            )
        ref = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), shifted.flatten(), reduction="sum") / 13
        assert acc is None
        _compare(loss, ref, (x, w))
        logits = ((x @ w.T) / 30).tanh() * 30
    zero, acc = flce._compute_gemma4_fused_loss(
        x, w, None, torch.full_like(shifted, -100), softcap=30.0, valid_count=0
    )
    assert zero == acc == 0
    assert all(g.count_nonzero() == 0 for g in torch.autograd.grad(zero, (x, w)))
    with pytest.raises(RuntimeError, match="count"):
        flce._compute_gemma4_fused_loss(x, w, labels, None, softcap=30.0, valid_count=1)


@pytest.mark.parametrize("planned", [True, False])
def test_long_decoder_replay_respects_rank_budget(planned, monkeypatch):
    # Use a small feature dimension to test checkpoint placement with CPU autograd.
    class Layer:
        hidden_size = 4
        hidden_size_per_layer_input = 0
        enable_moe_block = True
        config = SimpleNamespace(rms_norm_eps=1e-6, num_kv_shared_layers=0)
        layer_scalar = torch.ones(1)
        gradient_checkpointing = False

        def forward(self, hidden_states):
            raise AssertionError("Expected the fused path")

    layer = Layer()
    layer.experts = SimpleNamespace(ep_size=8)
    if planned:
        layer.experts._gemma_activation_budget = (1, 2)
    calls = []

    def decoder(self, x, *args):
        scope = active_recompute_scope()
        calls.append(None if scope is None else scope.is_recompute)
        return x.sin()

    monkeypatch.setattr(dec, "_eligible", lambda *args: True)
    monkeypatch.setattr(dec, "_decoder", decoder)
    monkeypatch.setattr(dec, "warm_residual", lambda *args: None)
    monkeypatch.delenv("HALO_OPT_GEMMA4_LONG_REPLAY", raising=False)
    dec._patch_decoder(Layer)
    x = torch.randn(1, 16384, 4, requires_grad=True)
    layer.forward(x).sum().backward()
    assert calls == ([None] if planned else [False, True])
    torch.testing.assert_close(x.grad, x.detach().cos(), atol=0, rtol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
