"""Compare Qwen-shaped FLA calls in a fresh CPU-only Triton interpreter process."""

import importlib
import os
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch
import triton.language as tl
from fla.ops.common import chunk_delta_h
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fla.ops.gated_delta_rule.naive import naive_chunk_gated_delta_rule
from triton.runtime.autotuner import Autotuner
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch
from halo.kernels.gated_delta_backward_triton import gated_bwd_dq_dw_scores_bf16
from halo.kernels.gdn_chunk import GdnQkv, gdn_gate_grad, rectangular_backward, rectangular_layout
from halo.models import gated_delta_recompute as handoff

_dot = InterpreterBuilder.create_dot


_binary = InterpreterBuilder.binary_op


def _decode(x):
    if x.dtype == tl.bfloat16 and x.data.dtype == np.uint16:
        return TensorHandle((x.data.astype(np.uint32) << 16).view(np.float32), tl.float32)
    return x


def _cpu_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    # Triton 3.6 hands the BF16 bit patterns to NumPy matmul as unsigned integers.
    return _dot(self, _decode(a), _decode(b), d, input_precision, max_num_imprecise_acc)


def _cpu_binary(self, lhs, rhs, op):
    if lhs.dtype == rhs.dtype == tl.bfloat16 and op in (np.add, np.subtract, np.multiply):
        exact = op(_decode(lhs).data, _decode(rhs).data)
        bits = torch.from_numpy(np.asarray(exact)).bfloat16().view(torch.uint16).numpy()
        return TensorHandle(bits, tl.bfloat16)
    return _binary(self, lhs, rhs, op)


class _LoopIndex(int):
    # The interpreter returns Python integers for range(NT). FLA casts these indices to int64.
    def to(self, dtype):
        return tl.full((), int(self), dtype)


def _untimed(self, *args, **kwargs):
    self.nargs = dict(zip(self.arg_names, args, strict=False))
    config = next(iter(self.prune_configs(kwargs)))
    return self.fn.run(*args, **kwargs, **config.all_kwargs())


def _check_key_tiles():
    """Exercise partial key and value tiles, grouped heads, and a short final chunk."""
    gen = torch.Generator().manual_seed(92)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).mul_(0.1).bfloat16()

    q, k = (rand(1, 71, 1, 47) for _ in range(2))
    v, do, dv = (rand(1, 71, 2, 40) for _ in range(3))
    h, dh = (rand(2, 2, 40, 47) for _ in range(2))
    w = rand(1, 71, 2, 47)
    g = -torch.arange(71).view(1, 71, 1).expand(1, 71, 2).contiguous().float() * 0.07
    expected = chunk_bwd_dqkwg_torch(q, k, v, do, h, dh, w, g, dv=dv, state_v_first=True, chunk_size=64)
    dq, dk, dw = (torch.full_like(w, float("nan")) for _ in range(3))
    dg = torch.full_like(g, float("nan"))
    gated_bwd_dq_dw_scores_bf16[(2, 2)](
        q,
        k,
        v,
        do,
        h,
        dv,
        g,
        None,
        None,
        dq,
        dw,
        None,
        None,
        T=71,
        H=1,
        HV=2,
        K=47,
        V=40,
        BT=64,
        BK=16,
        VF=True,
        VARLEN=False,
        SCALE=47**-0.5,
        USE_DW=True,
        Dh=dh,
        Dk=dk,
        Dg=dg,
    )
    actual = (dq.sum(2, keepdim=True), dk.sum(2, keepdim=True), dw, dg)
    for value, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, ref, atol=1.1e-3, rtol=0.02)


def _check_gate_partials():
    # Compare the reductions independently of the recurrent state and its gradients.
    gdc = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    generator = torch.Generator().manual_seed(43)
    a, dg, dwy = (torch.randn(1, 128, 32, dtype=torch.bfloat16, generator=generator) for _ in range(3))
    log = torch.linspace(-3.0, 1.0, 32)
    bias = torch.linspace(-2.0, 2.0, 32)
    grad = gdc.chunk_local_cumsum(dg.float() + dwy.float(), chunk_size=64, reverse=True)
    expected = gdc.gdn_gate_bwd(g=a, A_log=log, dt_bias=bias, dyg=grad)
    actual = gdn_gate_grad(dg.float(), dwy.float(), a, log, bias)
    for lhs, rhs in zip(expected, actual, strict=True):
        assert torch.equal(lhs, rhs)


def _compare(t, dtype, seed):
    torch.manual_seed(seed)
    x = torch.randn(1, t, 8192, dtype=dtype, requires_grad=True)
    a = torch.randn(1, t, 32, dtype=dtype, requires_grad=True)
    b = torch.randn_like(a, requires_grad=True)
    log = torch.linspace(-3.0, 1.0, 32, requires_grad=True)
    bias = torch.linspace(-2.0, 0.0, 32, requires_grad=True)
    do = torch.randn(1, t, 32, 128, dtype=dtype)

    def execute(fused):
        if fused:
            q, k, v = GdnQkv.apply(x)
        else:
            q, k, v = (p.unflatten(-1, (-1, 128)) for p in x.split([2048, 2048, 4096], -1))
        out, _ = chunk_gated_delta_rule(
            q,
            k,
            v,
            a,
            b.sigmoid(),
            use_qk_l2norm_in_kernel=not fused,
            use_gate_in_kernel=True,
            A_log=log,
            dt_bias=bias,
        )
        return out.detach(), *torch.autograd.grad(out, (x, a, b, log, bias), do)

    with patch.object(handoff, "_in_checkpoint_recompute", return_value=False):
        stock = execute(False)
    gdc = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    tile = (
        patch.object(gdc, "chunk_bwd_dqkwg", wraps=rectangular_backward) if dtype == torch.bfloat16 else nullcontext()
    )
    with (
        tile as kernel,
        patch.object(handoff, "_in_checkpoint_recompute", return_value=True),
        patch.object(handoff, "supports_gdn_gate_grad", return_value=True),
        patch.object(handoff, "gdn_gate_grad", wraps=gdn_gate_grad) as gate,
    ):
        fused = execute(True)
        gate.assert_called_once()
        if kernel is not None:
            kernel.assert_called_once()
            call = kernel.call_args.kwargs
            args = {k: x.contiguous() if isinstance(x, torch.Tensor) else x for k, x in call.items()}
            assert rectangular_layout(**args), {
                k: (x.shape, x.dtype) if isinstance(x, torch.Tensor) else x for k, x in args.items()
            }
    if dtype == torch.float32:
        q, k, v = (p.unflatten(-1, (-1, 128)) for p in x.split([2048, 2048, 4096], -1))
        q, k = ((p / (p.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, dim=2) for p in (q, k))
        g = -log.exp() * torch.nn.functional.softplus(a + bias)
        out, _ = naive_chunk_gated_delta_rule(q, k, v, g, b.sigmoid())
        ref = out.detach(), *torch.autograd.grad(out, (x, a, b, log, bias), do)
        print("PyTorch maxima", [(v - r).abs().max().item() for v, r in zip(fused, ref, strict=True)], flush=True)
        for value, oracle in zip(fused, ref, strict=True):
            assert (value - oracle).abs().max() < 1e-3
    print("Stock maxima", [v.abs().max().item() for v in stock], flush=True)
    errors = {
        name: (v.float() - r.float()).abs().max().item()
        for name, v, r in zip(("output", "dqkv", "da", "db", "dlog", "dbias"), fused, stock, strict=True)
    }
    print(t, dtype, errors, flush=True)
    for actual, expected in zip(fused, stock, strict=True):
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
        assert (actual.float() - expected.float()).abs().max() < 1e-3


if __name__ == "__main__":
    assert os.environ["TRITON_INTERPRET"] == "1" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(2)
    Autotuner.run = _untimed
    InterpreterBuilder.create_dot = _cpu_dot
    InterpreterBuilder.binary_op = _cpu_binary
    chunk_delta_h.range = lambda *args: map(_LoopIndex, range(*args))
    handoff.patch_gdn_recompute_handoff()
    _check_key_tiles()
    _check_gate_partials()
    _compare(64, torch.float32, 42)
    _compare(128, torch.bfloat16, 43)
