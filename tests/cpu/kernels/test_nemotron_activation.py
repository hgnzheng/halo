#!/usr/bin/env python
"""Check permuted expert activations against BF16 PyTorch autograd without a GPU."""

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.interpreter import InterpretedFunction

from halo.kernels import nemotron_activation as activation
from tests.cpu.kernels.nemotron_triton import bf16_casts


@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("seed", range(5))
def test_permuted_expert_activations(monkeypatch, seed, swiglu):
    gen = torch.Generator().manual_seed(seed)
    cols = 3712 if swiglu else 1856
    # A padded leading dimension also exercises the narrow view of a DeepGEMM output.
    x = torch.randn(5, cols + 64, dtype=torch.bfloat16, generator=gen)[:, :cols].requires_grad_()
    grad = F.pad(torch.randn(5, 1856, dtype=x.dtype, generator=gen), (0, 64))[:, :1856]
    if swiglu:
        gate, up = x.chunk(2, dim=1)
        expected = F.silu(gate) * up
    else:
        expected = F.relu(x).square()
    (expected_dx,) = torch.autograd.grad(expected, x, grad)

    kernel = InterpretedFunction(activation._activation_kernel.fn)
    monkeypatch.setattr(activation, "_activation_kernel", kernel)
    monkeypatch.setattr(activation, "_supports_activation", lambda *_: True)
    with bf16_casts():
        result = activation.expert_activation(x, swiglu)
        (dx,) = torch.autograd.grad(result, x, grad)
        replay_dx, rebuilt = activation.expert_activation_backward(x.detach(), grad, swiglu, save_activation=True)
        only_dx, omitted = activation.expert_activation_backward(x.detach(), grad, swiglu)
    assert omitted is None
    for value in (result, rebuilt):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)
    for value in (dx, replay_dx, only_dx):
        torch.testing.assert_close(value, expected_dx, rtol=0, atol=0)


@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize(("backward", "write_y"), [(False, True), (True, False), (True, True)])
@pytest.mark.parametrize("padding", [0, 64])
def test_activation_compiles_sm90(swiglu, backward, write_y, padding):
    kernel = activation._activation_kernel
    constants = {
        "WIDTH": 1856,
        "STRIDE": (3712 if swiglu else 1856) + padding,
        "GRAD_STRIDE": (1856 + padding) if backward else 0,
        "SWIGLU": swiglu,
        "BLOCK": 1024,
    }
    if not backward:
        constants.update(Grad=None, DX=None)
    if not write_y:
        constants["Y"] = None
    signature = {name: "constexpr" if name in constants else "*bf16" for name in kernel.arg_names}
    src = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    asm = triton.compile(src, target=GPUTarget("cuda", 90, 32)).asm
    assert ".target sm_90" in asm["ptx"]
    assert asm["cubin"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
