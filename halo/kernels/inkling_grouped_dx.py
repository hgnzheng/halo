"""SM90 block-scaled frozen expert input gradients with a fixed allocation for changing routes."""

import logging
from functools import lru_cache

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.deepgemm_cast_triton import TILE, cast_weight_blocks_to_fp8

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _backend():
    import deep_gemm  # noqa: PLC0415 - available only in supported GPU images

    if deep_gemm.get_mk_alignment_for_contiguous_layout() != TILE:
        raise RuntimeError("Mini grouped input gradients require 128-row alignment")
    return deep_gemm.m_grouped_fp8_gemm_nt_contiguous


def cache_size(weights):
    return sum(w.numel() + 4 * (w.numel() // (TILE * TILE)) for w in weights)


def choose_block_cache(opts, weights, free, tokens):
    """Decide before moving the first BF16 parameter. Reserve space for checkpointed eager training."""
    if opts.w13_grouped not in ("auto", "deepgemm"):
        return False
    supported = (
        opts.fp8_moe_mode == "full"
        and opts.fp8_projections == "both"
        and opts.budget_dx
        and not opts.direct_dx
        and all(w.size(1) % TILE == w.size(2) % TILE == 0 for w in weights)
    )
    if not supported:
        if opts.w13_grouped == "deepgemm":
            raise ValueError("DeepGEMM needs both aligned frozen projections, full mode and the transpose cache")
        return False
    # Replacing both BF16 banks with two FP8 orientations is approximately memory neutral.
    # Leave room for the largest conversion, head workspace, and the eager checkpoint peak.
    extra = 2 * cache_size(weights) - sum(w.nbytes for w in weights)
    reserve = 3 * max(w.nbytes for w in weights) + max(0, tokens) * (2 << 20)
    if opts.w13_grouped == "auto" and free < extra + reserve:
        logger.info("Mini using budgeted native transposes with %d bytes free before conversion", free)
        return False
    try:
        _backend()
    except (ImportError, AttributeError, RuntimeError) as exc:
        if opts.w13_grouped == "deepgemm":
            raise
        logger.warning("Mini using native transposes because DeepGEMM is unavailable (%s)", exc)
        return False
    return True


def pack_dx(weight):
    # The loader exposes [expert, input, output]. NT backward needs this exact
    # order, physically contiguous, even when the loader supplied a strided view.
    return cast_weight_blocks_to_fp8(weight)


@triton.jit
def _aligned_rows(Ends, Dest, Groups, E: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    e = tl.arange(0, E)
    end = tl.load(Ends + e)
    start = tl.load(Ends + e - 1, e > 0, 0)
    blocks = (end - start + BLOCK - 1) // BLOCK
    stop = tl.cumsum(blocks, axis=0)
    selected = (tile < stop) & (tile >= stop - blocks)
    owner = tl.sum(tl.where(selected, e, 0), 0)
    first = tl.sum(tl.where(selected, start + (tile - stop + blocks) * BLOCK, 0), 0)
    last = tl.sum(tl.where(selected, end, 0), 0)
    i = tl.arange(0, BLOCK)
    dst = tile * BLOCK + i
    valid = first + i < last
    tl.store(Dest + first + i, dst, valid)
    tl.store(Groups + dst, tl.where(valid, owner, -1))


def aligned_rows(ends, rows):
    """Map each sorted route to its padded position without reading expert sizes on the host."""
    experts = len(ends)
    if experts != triton.next_power_of_2(experts) or ends.dtype != torch.int32 or not ends.is_contiguous():
        raise ValueError("expected contiguous int32 cumulative ends for a power-of-two expert count")
    tiles = triton.cdiv(rows + (TILE - 1) * experts, TILE)
    dst = ends.new_empty(rows)
    groups = ends.new_empty(tiles * TILE)
    _aligned_rows[(tiles,)](ends, dst, groups, experts, TILE)
    return dst, groups


@triton.jit
def _store_block(x, Q, S, dst, col, block, K: tl.constexpr, PAD: tl.constexpr):
    peak = tl.max(tl.abs(x), 0)
    scale = tl.where(peak == 0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
    tl.store(Q + dst * K + col, x * tl.div_rn(1.0, scale))
    # TMA reads M-major activation scales on SM90.
    tl.store(S + block * PAD + dst, scale)


@triton.jit
def _pack_gradient(X, Dest, Q, S, K: tl.constexpr, PAD: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    dst = tl.load(Dest + row).to(tl.int64)
    block = tl.program_id(1)
    col = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row.to(tl.int64) * STRIDE + col).to(tl.float32)
    _store_block(x, Q, S, dst, col, block, K, PAD)


def operand(dst, groups, width):
    q = groups.new_empty((len(groups), width), dtype=torch.float8_e4m3fn)
    scales = groups.new_empty((width // TILE, len(groups)), dtype=torch.float32).T
    return q, scales


def down_operand(dy, dst, groups):
    if dy.stride(1) != 1:
        dy = dy.contiguous()
    k = dy.shape[1]
    q, scales = operand(dst, groups, k)
    _pack_gradient[(len(dst), k // TILE)](dy, dst, q, scales, k, len(groups), dy.stride(0), TILE, num_warps=1)
    return q, scales


def grouped_dx(a, codes, scales, groups):
    out = codes.new_empty((len(groups), codes.size(1)), dtype=torch.bfloat16)
    _backend()(a, (codes, scales), out, groups, recipe=(1, TILE, TILE))
    return out


@triton.jit
def _weighted_operand(
    Grad,
    Weight,
    Token,
    Expert,
    Dest,
    Q,
    S,
    DW,
    K: tl.constexpr,
    PAD: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    dst = tl.load(Dest + row).to(tl.int64)
    token = tl.load(Token + row).to(tl.int64)
    weight = tl.load(Weight + row).to(tl.float32)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    # Keep the reduction order of weighted_unpermute_backward. Quantize its
    # BF16 expert gradient in registers, straight into the padded row.
    for i in range(tl.cdiv(K, BLOCK)):
        col = i * BLOCK + tl.arange(0, BLOCK)
        dy = tl.load(Grad + token * STRIDE + col, col < K, 0).to(tl.float32)
        y = tl.load(Expert + row * K + col, col < K, 0).to(tl.float32)
        dot += dy * y
        grad = (dy * weight).to(tl.bfloat16).to(tl.float32)
        tiles = tl.reshape(grad, (BLOCK // TILE_K, TILE_K))
        peak = tl.max(tl.abs(tiles), 1)
        scale = tl.where(peak == 0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
        codes = tiles * tl.div_rn(1.0, scale)[:, None]
        j = i * (BLOCK // TILE_K) + tl.arange(0, BLOCK // TILE_K)
        tl.store(S + j * PAD + dst, scale, j < K // TILE_K)
        tl.store(Q + dst * K + col, tl.reshape(codes, (BLOCK,)), col < K)
    tl.store(DW + row, tl.sum(dot, 0))


def weighted_operand(dy, dst, groups, weights, token_idx, expert):
    k = dy.size(1)
    if dy.stride(1) != 1:
        dy = dy.contiguous()
    q, scales = operand(dst, groups, k)
    dw = torch.empty_like(weights)
    _weighted_operand[(len(dst),)](
        dy, weights, token_idx, expert, dst, q, scales, dw, k, len(groups), dy.stride(0), 1024, TILE
    )
    return (q, scales), dw
