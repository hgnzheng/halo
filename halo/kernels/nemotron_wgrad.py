"""Expert weight gradients from sorted, unpadded token rows and their cumulative ends."""

import torch
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm_grads


@triton.jit
def _ragged_dw(
    x,
    dy,
    ends,
    dw,
    K: tl.constexpr,
    N: tl.constexpr,
    X_ROW: tl.constexpr,
    X_COL: tl.constexpr,
    D_ROW: tl.constexpr,
    D_COL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BR: tl.constexpr,
    SQUARE: tl.constexpr,
):
    e = tl.program_id(2)
    k = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    start = tl.load(ends + e - 1, mask=e > 0, other=0)
    stop = tl.load(ends + e)
    acc = tl.full((BM, BN), 0, tl.float32)
    for offset in range(0, tl.cdiv(stop - start, BR)):
        r = start + offset * BR + tl.arange(0, BR)
        a = tl.load(
            x + r[:, None].to(tl.int64) * X_ROW + k[None, :] * X_COL, (r < stop)[:, None] & (k < K)[None, :], other=0.0
        )
        b = tl.load(
            dy + r[:, None].to(tl.int64) * D_ROW + n[None, :] * D_COL,
            (r < stop)[:, None] & (n < N)[None, :],
            other=0.0,
        )
        if SQUARE:
            a = (a.to(tl.float32) * a.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(tl.trans(a), b, acc, out_dtype=tl.float32)
    tl.store(dw + (e.to(tl.int64) * K + k[:, None]) * N + n[None, :], acc, (k < K)[:, None] & (n < N)[None, :])


def ragged_wgrad(x, dy, ends, *, square=False):
    k, n = x.shape[1], dy.shape[1]
    if (
        x.shape[0] != dy.shape[0]
        or x.dtype != torch.bfloat16
        or x.dtype != dy.dtype
        or ends.ndim != 1
        or ends.dtype != torch.int32
        or not ends.is_contiguous()
    ):
        raise ValueError("Expected aligned BF16 activation and gradient rows, and contiguous int32 expert ends")
    dw = x.new_empty((ends.numel(), k, n))
    grid = (triton.cdiv(k, 128), triton.cdiv(n, 64), ends.numel())
    _ragged_dw[grid](x, dy, ends, dw, k, n, *x.stride(), *dy.stride(), 128, 64, 32, square)
    return dw


def expert_wgrad(x, w, dy, ends, *, square=False):
    # Short reductions read one irregular segment per expert. Keep CUTLASS for long reductions.
    if (
        x.is_cuda
        and x.dtype == dy.dtype == torch.bfloat16
        and ends.numel() == 16
        and x.shape[0] <= 16384
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and env_flag("HALO_NEMOTRON_RAGGED_DW", True)
    ):
        return ragged_wgrad(x, dy, ends, square=square)
    return grouped_mm_grads(x * x if square else x, w, dy, ends, False, True)[1]
