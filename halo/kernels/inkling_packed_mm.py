"""Grouped BF16 GEMM using the loader-verified release decoding tables."""

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_ranges(Offs, Ranges, E: tl.constexpr, BM: tl.constexpr, BE: tl.constexpr):
    # Compute the ragged M schedule once for every output column tile.
    tile = tl.program_id(0)
    experts = tl.arange(0, BE)
    ends = tl.load(Offs + experts, experts < E, 0)
    e = tl.sum(((experts < E) & (tile >= ends // BM + experts + 1)).to(tl.int32), 0)
    start = tl.load(Offs + e - 1, (e > 0) & (e < E), 0)
    end = tl.load(Offs + e, e < E, 0)
    first = start + (tile - start // BM - e) * BM
    tl.store(Ranges + tile * 3, e)
    tl.store(Ranges + tile * 3 + 1, first)
    tl.store(Ranges + tile * 3 + 2, end)


@triton.jit
def _decoded_tile(
    Data,
    Scales,
    Table,
    e,
    rows,
    col_base,
    N: tl.constexpr,
    K: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    FP4: tl.constexpr,
):
    bank_row = e.to(tl.int64) * N + rows[:, None]
    group: tl.constexpr = 16 if FP4 else 32
    scales = tl.load(Scales + bank_row * (K // group) + col_base // group + tl.arange(0, BC // group)[None, :])
    if FP4:
        packed = tl.load(Data + bank_row * (K // 2) + col_base // 2 + tl.arange(0, BC // 2)[None, :])
        codes = tl.interleave(packed & 15, packed >> 4)
        base = (e * 256 + scales.to(tl.int32)) * 16
    else:
        codes = tl.load(Data + bank_row * K + col_base + tl.arange(0, BC)[None, :])
        base = scales.to(tl.int32) * 256
    indices = base[:, :, None] + tl.reshape(codes.to(tl.int32), (BR, BC // group, group))
    return tl.load(Table + tl.reshape(indices, (BR, BC)))


@triton.jit
def _packed_mm(
    X,
    Ranges,
    Data,
    Scales,
    Table,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    FP4: tl.constexpr,
    DX: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Adjacent M CTAs share decoded-weight source bytes in L2.
    tile = tl.program_id(0)
    e = tl.load(Ranges + tile * 3)
    first = tl.load(Ranges + tile * 3 + 1)
    end = tl.load(Ranges + tile * 3 + 2)
    if first < end:
        m = first + tl.arange(0, BM)
        nb = tl.program_id(1) * BN
        n = nb + tl.arange(0, BN)
        k = tl.arange(0, BK)
        red: tl.constexpr = N if DX else K
        out: tl.constexpr = K if DX else N
        acc = tl.full((BM, BN), 0, tl.float32)
        for j in range(red // BK):
            kk = j * BK + k
            x = tl.load(X + m[:, None].to(tl.int64) * red + kk[None, :], m[:, None] < end, other=0)
            if DX:
                w = _decoded_tile(Data, Scales, Table, e, kk, nb, N, K, BK, BN, FP4)
            else:
                w = tl.trans(_decoded_tile(Data, Scales, Table, e, n, j * BK, N, K, BN, BK, FP4))
            acc = tl.dot(x, w, acc)
        tl.store(Y + m[:, None].to(tl.int64) * out + n[None, :], acc, m[:, None] < end)


def project(x, ends, data, scales, table, fp4, dx):
    experts, n, stored_k = data.shape
    k = stored_k * (2 if fp4 else 1)
    if n % 64 or k % 64 or x.shape[1] != (n if dx else k) or x.dtype != torch.bfloat16:
        raise ValueError("Inkling packed GEMM needs BF16 activations and aligned Mini expert dimensions")
    width = k if dx else n
    rows = x.shape[0]
    y = x.new_empty((rows, width))
    if rows:
        bm = 64 if rows >= experts * 64 else 32
        bn = 128 if width % 128 == 0 else 64
        tiles = rows // bm + experts
        ranges = torch.empty((tiles, 3), device=x.device, dtype=torch.int32)
        _tile_ranges[(tiles,)](ends.contiguous(), ranges, experts, bm, triton.next_power_of_2(experts))
        _packed_mm[(tiles, width // bn)](
            x.contiguous(),
            ranges,
            data.view(torch.uint8),
            scales.view(torch.uint8),
            table,
            y,
            n,
            k,
            fp4,
            dx,
            bm,
            bn,
            64,
            num_warps=4,
        )
    return y


class PackedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ends, data, scales, table, fp4):
        ctx.save_for_backward(ends, data, scales, table)
        ctx.fp4 = fp4
        return project(x, ends, data, scales, table, fp4, False)

    @staticmethod
    def backward(ctx, dy):
        return project(dy, *ctx.saved_tensors, ctx.fp4, True), None, None, None, None, None


def decode_expert(data, scales, table, fp4):
    """Decode one expert in linear-weight [output, input] order."""
    byte = data.view(torch.uint8).int()
    codes = torch.stack((byte & 15, byte >> 4), -1).flatten(-2) if fp4 else byte
    scale = scales.view(torch.uint8).int().repeat_interleave(16 if fp4 else 32, dim=-1)
    return table.flatten()[(scale * table.shape[-1] + codes).long()]
