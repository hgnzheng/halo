"""Hopper expert projections with a shared dispatched FP8 operand and BF16 gradients."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.deepgemm_cast_triton import cast_rows_to_fp8


class Received(NamedTuple):
    counts: tuple[int, ...]
    data: torch.Tensor
    scales: torch.Tensor


def pack_rows(x):
    # GPT-OSS has width 2880. The final scale block is only half full.
    width = triton.cdiv(x.shape[1], 128) * 128
    index = torch.arange(x.size(0), device=x.device, dtype=torch.int32)
    return cast_rows_to_fp8(x, index, width)


@triton.jit
def _decode(Q, S, Y, H: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    scale = tl.load(S + row * (K // 128) + tl.program_id(1))
    values = tl.load(Q + row * K + col).to(tl.float32)
    # Explicit round-to-nearest-even also works for nonbinary dispatch scales
    # on interpreters whose default float32 to BF16 conversion truncates.
    bits = (values * scale).to(tl.uint32, bitcast=True)
    high = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    high = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, high)
    result = high.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    tl.store(Y + row * H + col, result, col < H)


def unpack_rows(received, hidden):
    # Proxy for the straight-through dispatch backward and the BF16 weight
    # gradients. The forward GEMM consumes the original bytes and scales.
    q, scales = received
    rows, width = q.shape
    out = q.new_empty(rows, hidden, dtype=torch.bfloat16)
    if rows:
        _decode[(rows, width // 128)](q, scales.contiguous(), out, hidden, width)
    return out


@triton.jit
def _cast_nt(
    w,
    up,
    q,
    scales,
    K: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
    NP: tl.constexpr,
    PAIR: tl.constexpr,
):
    # Read the two separate [E,K,N] parameters in their native order. Interleave
    # output channels while transposing and padding for Hopper's NT kernel.
    e = tl.program_id(2).to(tl.int64)
    b = tl.program_id(0)
    k = tl.program_id(1) * 128 + tl.arange(0, 128)
    if PAIR:
        n = b * 64 + tl.arange(0, 64)
        offsets = (e * K + k[:, None]) * N + n[None, :]
        live = (k < K)[:, None] & (n < N)[None, :]
        g = tl.load(w + offsets, live, other=0.0)
        u = tl.load(up + offsets, live, other=0.0)
        pair = tl.reshape(tl.join(g, u), (128, 128))
        values = tl.trans(pair).to(tl.float32)
    else:
        n = b * 128 + tl.arange(0, 128)
        offsets = (e * K + k[:, None]) * N + n[None, :]
        live = (k < K)[:, None] & (n < N)[None, :]
        values = tl.trans(tl.load(w + offsets, live, other=0.0)).to(tl.float32)
    amax = tl.max(tl.max(tl.abs(values), axis=1), axis=0)
    scale = tl.where(amax == 0, 1.0, amax / 448.0)
    r = b * 128 + tl.arange(0, 128)
    data = tl.clamp(values / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q + (e * NP + r[:, None]) * KP + k[None, :], data)
    tl.store(scales + (e * (NP // 128) + b) * (KP // 128) + tl.program_id(1), scale)


def _product(q, scales, bank, ids):
    import deep_gemm  # noqa: PLC0415 - optional CUDA backend

    pair = isinstance(bank, tuple)
    weight, second = bank if pair else (bank, bank)
    experts, k, n = weight.shape
    kp = triton.cdiv(k, 128) * 128
    np = triton.cdiv(n * (2 if pair else 1), 128) * 128
    if not weight.is_contiguous() or not second.is_contiguous() or kp != q.shape[1]:
        raise ValueError("Expected contiguous [expert, input, output] banks and 128-aligned input")
    packed = q.new_empty((experts, np, kp))
    factors = scales.new_empty((experts, np // 128, kp // 128))
    _cast_nt[(np // 128, kp // 128, experts)](weight, second, packed, factors, k, n, kp, np, pair, num_warps=8)
    result = q.new_empty(q.size(0), np, dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
        (q, scales), (packed, factors), result, ids, recipe=(1, 128, 128), disable_ue8m0_cast=True
    )
    return result[:, : n * (2 if pair else 1)]


class _GateUp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, offsets, ids, q, scales):
        ctx.save_for_backward(x, gate, up, offsets)
        # Interleave on output channels. Backward writes ordinary contiguous
        # gradients for each original parameter, without a stride-2 grouped GEMM.
        bank = (gate, up) if q.is_cuda else torch.stack((gate.mT, up.mT), dim=2).flatten(1, 2)
        y = _product(q, scales, bank, ids)
        return y[:, ::2], y[:, 1::2]

    @staticmethod
    def backward(ctx, dg, du):
        x, gate, up, offsets = ctx.saved_tensors
        dxg, dwg = grouped_mm_grads(x, gate, dg.contiguous(), offsets, True, True)
        dxu, dwu = grouped_mm_grads(x, up, du.contiguous(), offsets, True, True)
        return dxg.add_(dxu), dwg, dwu, None, None, None, None


def fp8_gate_up(x, gate, up, ends, groups, idx, received):
    if isinstance(received, Received):
        # Gather the wire bytes directly. Even a second FP8 conversion can change rounding.
        q = received.data.view(torch.uint8).index_select(0, idx).view(received.data.dtype)
        scales = received.scales.index_select(0, idx)
    else:
        q, scales = pack_rows(x)
    return _GateUp.apply(x, gate, up, ends, groups, q, scales)


def fp8_down(x, weight, groups):
    return _product(*pack_rows(x), weight, groups)
