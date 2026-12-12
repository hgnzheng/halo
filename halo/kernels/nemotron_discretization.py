"""Pointwise discretization and parameter-gradient reductions for Lightning's SSD scan."""

import torch
import triton
import triton.language as tl

from halo.kernels.nemotron_precision import bf16


@triton.jit(do_not_specialize=["n"])
def _discretize(X, Delta, A, V, LogDecay, n, T: tl.constexpr):
    # Consecutive rows here are heads, each with 64 channels and one time step.
    row = tl.program_id(0).to(tl.int64) * T + tl.arange(0, T)
    col = row[:, None] * 64 + tl.arange(0, 64)[None, :]
    dt = tl.load(Delta + row, row < n, 0.0)
    a = tl.load(A + (row % 64)).to(tl.float32)
    x = tl.load(X + col, (row < n)[:, None], 0).to(tl.float32)
    tl.store(V + col, x * dt[:, None], (row < n)[:, None])
    tl.store(LogDecay + row, a * dt, row < n)


def discretize(x, delta, a):
    """Compute x Δ and A Δ together, both on the initial scan and on backward reconstruction."""
    if (
        x.shape[-2:] != (64, 64)
        or x.shape[:-1] != delta.shape
        or a.shape != (64,)
        or x.dtype != torch.bfloat16
        or delta.dtype != torch.float32
        or not (x.is_contiguous() and delta.is_contiguous() and a.is_contiguous())
        or not (x.device == delta.device == a.device)
        or not x.numel()
    ):
        raise ValueError("Expected contiguous Lightning scan inputs and FP32 steps")
    v = torch.empty_like(x, dtype=torch.float32)
    g = torch.empty_like(delta)
    _discretize[(triton.cdiv(delta.numel(), 32),)](x, delta, a, v, g, delta.numel(), 32)
    return v, g


@triton.jit(do_not_specialize=["n", "blocks"])
def _sum_adjoints(DA, DD, A, D, n, blocks, R: tl.constexpr):
    head = tl.program_id(0)
    ga = tl.full((R,), 0, tl.float32)
    gd = tl.full((R,), 0, tl.float32)
    for first in range(0, n, R):
        t = first + tl.arange(0, R)
        ix = (t // blocks * 64 + head) * blocks + t % blocks
        ga += tl.load(DA + ix, t < n, 0)
        gd += tl.load(DD + ix, t < n, 0)
    tl.store(A + head, tl.sum(ga, 0))
    if D.dtype.element_ty == tl.bfloat16:
        tl.store(D + head, bf16(tl.sum(gd, 0)))
    else:
        tl.store(D + head, tl.sum(gd, 0))


def sum_adjoints(da, dd, d):
    """Sum both [batch, head, time block] partials without a separate cast launch."""
    if (
        da.shape != dd.shape
        or da.ndim != 3
        or da.shape[1] != 64
        or d.shape != (64,)
        or not da.numel()
        or not da.is_contiguous()
        or not dd.is_contiguous()
        or not (da.device == dd.device == d.device)
    ):
        raise ValueError("Expected two contiguous partials for 64 scan heads")
    a_out = da.new_empty(64)
    d_out = d.new_empty(64)
    _sum_adjoints[(64,)](da, dd, a_out, d_out, da.shape[0] * da.shape[2], da.shape[2], 256)
    return a_out, d_out
