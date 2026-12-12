"""Run the fused paths in the Triton CPU interpreter with explicit BF16 checks."""

import importlib
import os
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton.language as tl
from causal_conv1d import cpp_functions
from fla.modules.norm import fused_norm_gate
from fla.ops.common import chunk_delta_h
from triton.runtime import interpreter
from triton.runtime.autotuner import Autotuner

from halo.kernels import gdn_conv
from halo.kernels.gdn_chunk import GdnQkv
from halo.kernels.moe_chunk_merge import join_chunk_grads, join_chunks
from halo.kernels.moe_route_weights import route_weights
from halo.model_loading.liger import compact_loss
from halo.models import gated_delta_recompute as handoff
from tests.cpu.kernels.gdn_interpreter import _cpu_binary, _cpu_dot, _LoopIndex, _untimed


def _causal(x, w):
    padded = F.pad(x.float(), (0, 0, 3, 0))
    acc = torch.zeros_like(x, dtype=torch.float32)
    for j in range(4):
        acc = acc + padded[:, j : j + x.size(1)] * w.float()[:, j]
    return (acc * (1.0 / (1.0 + torch.exp2(-acc * 1.4426950408889634)))).bfloat16()


def _cpu_conv_backward(x, weight, bias, dout, seq, initial, final, dx, return_initial, silu):
    assert bias is seq is initial is final is dx is None
    assert not return_initial and silu and x.stride(1) == dout.stride(1) == 1
    with torch.enable_grad():
        inputs = x.detach().requires_grad_(), weight.detach().requires_grad_()
        y = _causal(inputs[0].transpose(1, 2), inputs[1]).transpose(1, 2)
        return *torch.autograd.grad(y, inputs, dout), None, None


def _check_conv(dtype, *, native=False, batch=1):
    length = 64
    x = torch.randn(batch, length, 8192, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(8192, 4, dtype=dtype, requires_grad=True)
    b = torch.randn(batch, length, 32, dtype=x.dtype, requires_grad=True)
    expected = (*GdnQkv.apply(_causal(x, w)), b.sigmoid())
    grads = tuple(torch.randn_like(t) for t in expected)
    want = torch.autograd.grad(expected, (x, w, b), grads)
    # Pin the exp2 primitive on both CPU paths. NumPy and torch.exp2 have
    # different last bits. Neither emulates CUDA's approximate exponential.
    def exp2(self, arg):
        return interpreter.TensorHandle(torch.from_numpy(arg.data).exp2().numpy(), arg.dtype.scalar)

    with patch.object(interpreter.InterpreterBuilder, "create_exp2", exp2):
        actual = gdn_conv.ConvQkv.apply(_causal(x, w), None, b) if native else gdn_conv.ConvQkv.apply(x, w, b)
    with patch.object(cpp_functions, "causal_conv1d_bwd_function", _cpu_conv_backward):
        got = torch.autograd.grad(actual, (x, w, b), grads)
    errors = [int((a != b).sum()) for a, b in zip((*actual, *got), (*expected, *want), strict=True)]
    print("after native conv" if native else "conv", dtype, "Q K V beta dX dW dB mismatches", errors, flush=True)
    assert not any(errors)


def _check_slots():
    for n in (1, 255, 256, 257, 1023):
        raw = torch.randn(n + 3)
        slots = torch.randperm(n + 3, dtype=torch.int32)[:n]
        expected = raw[slots.long()].bfloat16()
        assert torch.equal(route_weights(raw, slots), expected)
        experts = torch.arange(n) % 4 - 1
        expected[experts < 0] = 0
        assert torch.equal(route_weights(raw, slots, padding=experts), expected)
        grad = torch.randn(n)
        destinations = torch.full((n + 3,), n, dtype=torch.int32)
        destinations[slots.long()] = torch.arange(n, dtype=torch.int32)
        reference = F.pad(grad.bfloat16().float(), (0, 1))[destinations.long()]
        assert torch.equal(route_weights(grad, destinations, backward=True), reference)
    print("routing coefficients and gradients exact", flush=True)


def _check_merge():
    a = [2, 0, 0, 1, 2, 1, 1, 0]
    b = [0, 2, 0, 2, 1, 0, 0, 1]
    for rank, dtype in ((0, torch.int32), (7, torch.int64)):

        def part(counts):
            n = sum(counts)
            prefix = torch.zeros((8, 8), dtype=torch.int32)
            prefix[:, rank] = torch.tensor(counts).cumsum(0)
            return (
                torch.randn(n, 2048).bfloat16(),
                torch.randint(-1, 32, (n, 8), dtype=dtype),
                torch.randn(n, 8),
                (prefix,),
                (),
            )

        parts = (part(a), part(b))
        x, ids, weights, index, inv = join_chunks(parts, rank)
        for got, lhs, rhs in zip((x, ids, weights), *[p[:3] for p in parts], strict=True):
            expected = torch.cat([v for pair in zip(lhs.split(a), rhs.split(b), strict=True) for v in pair])
            assert torch.equal(got, expected)
            assert torch.equal(got[inv], torch.cat([lhs, rhs]))
        dy = torch.randn_like(x)
        dl, dr = dy[inv].split([sum(a), sum(b)])
        assert torch.equal(join_chunk_grads(dl, dr, index), dy)
    print("two-chunk activation, routes, reverse dispatch and inverse exact", flush=True)


def _check_loss():
    x = torch.randn(13, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(128, 16, dtype=torch.bfloat16, requires_grad=True)
    t = torch.randint(len(w), (len(x),))
    for mean in (False, True):
        for accuracy in (False, True):
            # The CPU addmm implementation has no out_dtype option.
            def accumulate(base, a, b, *, beta, out_dtype, out):
                assert out_dtype == torch.float32
                product = a.float() @ b.float()
                return out.copy_(product if not beta else base + product)

            with patch.object(torch, "addmm", accumulate):
                loss, acc = compact_loss.CompactLoss.apply(x, w, t, mean, accuracy, 4)
                dx, dw = torch.autograd.grad(loss * 0.5, (x, w))
            ref = x.detach() @ w.detach().T
            if accuracy:
                assert torch.equal(acc, (ref.argmax(-1) == t).float().mean())
            expected = F.cross_entropy(ref.float(), t, reduction="mean" if mean else "sum")
            torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-5)
            hits = torch.empty(len(t)) if accuracy else None
            compact_loss._loss_in_place(ref, t, torch.empty(len(t)), hits, len(t), mean)
            assert torch.equal(dx, (ref @ w.detach()) * 0.5)
            assert torch.equal(dw, (ref.T.float() @ x.detach().float()).bfloat16() * 0.5)
    for mask in (t % 2 == 0, torch.ones_like(t, dtype=torch.bool)):
        labels = t.masked_fill(mask, -100)
        with patch.object(torch, "addmm", accumulate):
            loss, acc = compact_loss.CompactLoss.apply(x, w, labels, False, True, 4, True)
            dx, dw = torch.autograd.grad(loss, (x, w))
        ref = x.detach() @ w.detach().T
        torch.testing.assert_close(loss, F.cross_entropy(ref.float(), labels, reduction="sum"))
        assert torch.equal(acc, (ref.argmax(-1) == labels).sum() / (~mask).sum().clamp_min(1))
        compact_loss._loss_in_place(ref, labels, torch.zeros(len(t)), None, len(t), False)
        assert torch.equal(dx, ref @ w.detach())
        assert torch.equal(dw, (ref.T.float() @ x.detach().float()).bfloat16())
    print("compact loss and both gradients verified", flush=True)


def _check_chunk():
    gdc = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    Autotuner.run = _untimed
    interpreter.InterpreterBuilder.create_dot = _cpu_dot
    interpreter.InterpreterBuilder.binary_op = _cpu_binary
    chunk_delta_h.range = lambda *args: map(_LoopIndex, range(*args))
    fused_norm_gate.get_multiprocessor_count = lambda _index: 32
    handoff.patch_gdn_recompute_handoff()
    x = torch.randn(1, 128, 8192, dtype=torch.bfloat16)
    q, k, v = GdnQkv.apply(x)
    z = torch.randn_like(v)
    a = torch.randn(1, 128, 32, dtype=x.dtype)
    beta = torch.randn_like(a).sigmoid()
    log, bias = torch.linspace(-3, 0, 32), torch.linspace(-1, 1, 32)
    weight = torch.randn(128, dtype=x.dtype)
    inputs = (q, k, v, a, beta, log, bias, z, weight)
    for t in inputs:
        t.requires_grad_()
    dy = torch.randn_like(z)
    with patch.object(handoff, "_in_checkpoint_recompute", return_value=True):
        raw, _ = gdc.chunk_gated_delta_rule(
            q, k, v, a, beta, use_gate_in_kernel=True, A_log=log, dt_bias=bias, use_qk_l2norm_in_kernel=False
        )
        out = fused_norm_gate.rms_norm_gated(raw, z, weight=weight, bias=None, activation="silu", eps=1e-6)
        want = torch.autograd.grad(out, inputs, dy)
    y = handoff._GatedChunk.apply(gdc, *inputs, 1e-6)
    got = torch.autograd.grad(y, inputs, dy)
    mismatches = [int((l != r).sum()) for l, r in zip((out, *want), (y, *got), strict=True)]
    print("chunk output and all nine gradients, mismatches", mismatches, flush=True)
    assert not any(mismatches)


if __name__ == "__main__":
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["TRITON_INTERPRET"] == "1"
    # The image interpreter passes None to _convert_float, truncating instead
    # of rounding FP32 to BF16. Model only the cast with PyTorch's IEEE conversion.
    convert = interpreter._convert_float

    def rounded(value, src, dst, mode):
        if src == tl.float32 and dst == tl.bfloat16 and mode is None:
            return torch.from_numpy(value.copy()).bfloat16().view(torch.uint16).numpy()
        return convert(value, src, dst, mode)

    interpreter._convert_float = rounded

    # Model one FP32 rounding for FMA. The interpreter normally rounds twice.
    def fma(self, x, y, z):
        return interpreter.TensorHandle((x.data.astype("float64") * y.data + z.data).astype("float32"), z.dtype.scalar)

    interpreter.InterpreterBuilder.create_fma = fma
    torch.manual_seed(114)
    if len(sys.argv) > 1:
        _check_chunk()
        sys.exit(0)
    _check_slots()
    for seed in (114, 724, 0, 1, 2):
        print("seed", seed, flush=True)
        torch.manual_seed(seed)
        _check_conv(torch.bfloat16)
    torch.manual_seed(0)
    _check_conv(torch.bfloat16, batch=2)
    _check_loss()
    _check_merge()
    torch.manual_seed(724)
    _check_conv(torch.bfloat16, native=True)
