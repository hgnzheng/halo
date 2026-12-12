"""Expert weight gradients from sorted, unpadded token rows and their cumulative ends."""

from functools import cache

import torch
import triton
import triton.language as tl

executed_precisions: set[str] = set()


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
    FP8: tl.constexpr,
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
        if FP8:
            # Each 128-token reduction block belongs to exactly one expert.
            af, bf = a.to(tl.float32), b.to(tl.float32)
            sa = tl.max(tl.abs(af), axis=0) / 448.0
            sb = tl.max(tl.abs(bf), axis=0) / 448.0
            sa, sb = tl.where(sa == 0.0, 1.0, sa), tl.where(sb == 0.0, 1.0, sb)
            aq = tl.clamp(af / sa[None, :], -448.0, 448.0).to(tl.float8e4nv)
            bq = tl.clamp(bf / sb[None, :], -448.0, 448.0).to(tl.float8e4nv)
            acc += tl.dot(tl.trans(aq), bq, out_dtype=tl.float32) * sa[:, None] * sb[None, :]
        else:
            acc = tl.dot(tl.trans(a), b, acc, out_dtype=tl.float32)
    tl.store(dw + (e.to(tl.int64) * K + k[:, None]) * N + n[None, :], acc, (k < K)[:, None] & (n < N)[None, :])


@cache
def _hopper(device):
    return torch.cuda.get_device_capability(device) == (9, 0)


def _dw_tiles(k, n, *, fp8, hopper):
    # Keep the reduction tile and accumulation order. Wider output tiles
    # reuse each load for more columns. The 704-wide bank has 11 full rows of tiles.
    if hopper and not fp8:
        if (k, n) == (2816, 1408):
            return 128, 128, 32
        if (k, n) == (704, 2816):
            return 64, 128, 32
    return 64, 64, 128 if fp8 else 32


def ragged_wgrad(x, dy, ends, *, fp8=False):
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
    hopper = x.is_cuda and _hopper(x.device)
    bm, bn, br = _dw_tiles(k, n, fp8=fp8, hopper=hopper)
    grid = (triton.cdiv(k, bm), triton.cdiv(n, bn), ends.numel())
    _ragged_dw[grid](
        x, dy, ends, dw, k, n, *x.stride(), *dy.stride(), bm, bn, br, fp8, num_warps=8 if bm == 128 else 4
    )
    executed_precisions.add("fp8" if fp8 else "bf16")
    return dw
