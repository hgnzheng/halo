"""Ragged SM90 FP8 matmul with one FP32 scale per row and expert output channel."""

import torch
import triton
import triton.language as tl

from halo.kernels import inkling_mini


@triton.jit
def _tile_list(Ends, Tiles, E: tl.constexpr, BE: tl.constexpr, BM: tl.constexpr):
    tile = tl.program_id(0)
    experts = tl.arange(0, BE)
    end = tl.load(Ends + experts, experts < E, 0)
    start = tl.load(Ends + experts - 1, (experts > 0) & (experts < E), 0)
    counts = (end - start + BM - 1) // BM
    cumul = tl.cumsum(counts, 0)
    active = (tile >= cumul - counts) & (tile < cumul)
    owner = tl.sum(tl.where(active, experts, 0), 0)
    row = tl.sum(tl.where(active, start + (tile - cumul + counts) * BM, 0), 0)
    limit = tl.sum(tl.where(active, end, 0), 0)
    tl.store(Tiles + tile * 3, owner)
    tl.store(Tiles + tile * 3 + 1, row)
    tl.store(Tiles + tile * 3 + 2, limit)


@triton.jit
def _grouped_fp8(
    A,
    B,
    SA,
    SB,
    Tiles,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DIRECT: tl.constexpr = False,
):
    tile = tl.program_id(0)
    base = tl.load(Tiles + 3 * tile + 1)
    limit = tl.load(Tiles + 3 * tile + 2)
    if base < limit:
        expert = tl.load(Tiles + 3 * tile).to(tl.int64)
        row = base.to(tl.int64) + tl.arange(0, BM)
        col = tl.program_id(1) * BN + tl.arange(0, BN)
        red = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for i in range(tl.cdiv(K, BK)):
            k = i * BK + red
            x = tl.load(A + row[:, None] * K + k[None, :], (row[:, None] < limit) & (k[None, :] < K), 0.0)
            if DIRECT:
                # Backward reads the original [expert, output, input] codes.
                w = tl.load(
                    B + (expert * K + k[:, None]) * N + col[None, :], (k[:, None] < K) & (col[None, :] < N), 0.0
                )
            else:
                w = tl.trans(
                    tl.load(
                        B + (expert * N + col[:, None]) * K + k[None, :], (col[:, None] < N) & (k[None, :] < K), 0.0
                    )
                )
            acc += tl.dot(x, w, max_num_imprecise_acc=BK)
        sa = tl.load(SA + row, row < limit, 0)
        value = acc * sa[:, None]
        if not DIRECT:
            value *= tl.load(SB + expert * N + col, col < N, 0)[None, :]
        tl.store(Y + row[:, None] * N + col[None, :], value, (row[:, None] < limit) & (col[None, :] < N))


def scaled_grouped_mm(q, weight, row_scale, channel_scale, ends):
    """CUTLASS by default. The optional Triton candidate consumes the same packed codes and scales."""
    if inkling_mini.options.w13_grouped != "triton":
        return torch._scaled_grouped_mm(
            q, weight, row_scale, channel_scale, offs=ends, out_dtype=torch.bfloat16, use_fast_accum=False
        )
    return _triton_mm(q, weight, row_scale, channel_scale, ends, direct=False)


def direct_input_grad(q, weight, row_scale, ends):
    """The activation quantizer has already folded in the forward scales."""
    return _triton_mm(q, weight, row_scale, None, ends, direct=True)


def _triton_mm(q, weight, row_scale, channel_scale, ends, *, direct):
    rows, k = q.shape
    e, _, n = weight.shape
    if not (
        (weight if direct else weight.mT).is_contiguous()
        and weight.size(1) == k
        and ends.shape == (e,)
        and row_scale.shape == (rows,)
        and q.is_contiguous()
        and ends.is_contiguous()
        and row_scale.is_contiguous()
        and (direct or channel_scale.is_contiguous())
    ):
        raise ValueError("expected packed [E,N,K] storage and contiguous activation, scale and offset tensors")
    out = q.new_empty((rows, n), dtype=torch.bfloat16)
    if rows:
        bm, bn, bk = 64, 128, 64
        # sum(ceil(count_e / BM)) <= ceil(rows / BM) + E - 1, including empty experts.
        num_tiles = triton.cdiv(rows, bm) + e - 1
        tiles = ends.new_empty((num_tiles, 3))
        _tile_list[(num_tiles,)](ends, tiles, e, triton.next_power_of_2(e), bm)
        _grouped_fp8[(num_tiles, triton.cdiv(n, bn))](
            q,
            weight,
            row_scale,
            channel_scale,
            tiles,
            out,
            k,
            n,
            bm,
            bn,
            bk,
            direct,
            num_warps=4,
            num_stages=3,
            enable_fp_fusion=False,
        )
    return out
