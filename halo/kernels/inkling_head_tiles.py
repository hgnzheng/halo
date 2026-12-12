"""Softcapped vocabulary-tile reductions and in-place logit gradients for the frozen SFT head."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels import inkling_mini


@triton.jit
def _stats(
    L, P, Indices, V: tl.constexpr, N: tl.constexpr, CAP: tl.constexpr, TILES: tl.constexpr, TILE: tl.constexpr
):
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    j = tile * TILE + tl.arange(0, TILE)
    raw = tl.load(L + row * N + j, j < V, 0).to(tl.float32)
    z = CAP * libdevice.tanh(raw / CAP)
    # Enabled only for 0 < CAP <= 40. Neither exp nor the row sum over this
    # vocabulary can overflow float32. All tiles therefore share one scale.
    mass = tl.where(j < V, tl.exp(z), 0.0)
    i = row * TILES + tile
    tl.store(P + i * 3, tl.sum(mass, 0))
    tl.store(P + i * 3 + 1, tl.sum(mass * z, 0))
    best = tl.max(tl.where(j < V, z, -float("inf")), 0)
    tl.store(P + i * 3 + 2, best)
    tl.store(Indices + i, tl.min(tl.where((z == best) & (j < V), j, V), 0))


@triton.jit
def _rows(
    L,
    P,
    Indices,
    Y,
    R,
    Z,
    V: tl.constexpr,
    N: tl.constexpr,
    CAP: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, BLOCK)
    i = row * TILES + t
    mass = tl.sum(tl.load(P + i * 3, t < TILES, 0), 0)
    weighted = tl.sum(tl.load(P + i * 3 + 1, t < TILES, 0), 0)
    best = tl.load(P + i * 3 + 2, t < TILES, -float("inf"))
    indices = tl.load(Indices + i, t < TILES, V)
    predicted = tl.min(tl.where(best == tl.max(best, 0), indices, V), 0)
    y = tl.load(Y + row)
    raw_target = tl.load(L + row * N + y, (y >= 0) & (y < V), 0).to(tl.float32)
    lse = tl.log(mass)
    tl.store(Z + row, lse)
    tl.store(R + row * 3, tl.where(y == -100, 0.0, lse - CAP * libdevice.tanh(raw_target / CAP)))
    tl.store(R + row * 3 + 1, (predicted == y).to(tl.float32))
    tl.store(R + row * 3 + 2, tl.where(y == -100, 0.0, lse - weighted / mass))


@triton.jit
def _adjoint(L, Z, Y, DEN, V: tl.constexpr, N: tl.constexpr, CAP: tl.constexpr, TILE: tl.constexpr):
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    j = tile * TILE + tl.arange(0, TILE)
    raw = tl.load(L + row * N + j, j < V, 0).to(tl.float32)
    tanh = libdevice.tanh(raw / CAP)
    prob = tl.exp(CAP * tanh - tl.load(Z + row))
    target = tl.load(Y + row)
    dz = (prob - (j == target).to(tl.float32)) / tl.load(DEN)
    grad = ((dz * CAP) * tl.fma(-tanh, tanh, 1.0)) / CAP
    tl.store(L + row * N + j, tl.where((target != -100) & (j < V), grad, 0.0), j < N)


@triton.jit
def _quack_partials(
    L,
    P,
    Indices,
    Y,
    R,
    Logs,
    Gold,
    V: tl.constexpr,
    N: tl.constexpr,
    CAP: tl.constexpr,
    TILES: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    t = tl.arange(0, BLOCK)
    i = row * TILES + t
    mass = tl.load(P + i * 3, t < TILES, 0)
    tl.store(Logs + row * PAD + t, tl.log(mass), t < PAD)
    weighted = tl.sum(tl.load(P + i * 3 + 1, t < TILES, 0), 0)
    best = tl.load(P + i * 3 + 2, t < TILES, -float("inf"))
    indices = tl.load(Indices + i, t < TILES, V)
    predicted = tl.min(tl.where(best == tl.max(best, 0), indices, V), 0)
    y = tl.load(Y + row)
    raw = tl.load(L + row * N + y, (y >= 0) & (y < V), 0).to(tl.float32)
    tl.store(Gold + row, CAP * libdevice.tanh(raw / CAP))
    tl.store(R + row * 2, (predicted == y).to(tl.float32))
    total = tl.sum(mass, 0)
    tl.store(R + row * 2 + 1, tl.where(y == -100, 0.0, tl.log(total) - weighted / total))


def _quack_rows(logits, stats, indices, targets, vocab, cap, norm):
    # Quack's plain linear CE cannot cap the logits. Its CE primitive accepts
    # a separate target logit and reduces log(sum(exp(z))) across vocabulary
    # tiles. This retains the FP32 cap and avoids a second vocabulary GEMM.
    from quack.linear_cross_entropy import cross_entropy_fwd_out  # noqa: PLC0415 - optional training backend

    rows, width = logits.shape
    tiles = stats.size(1)
    pad = triton.cdiv(tiles, 8) * 8
    partials = stats.new_empty((rows, pad))
    gold, loss = torch.empty_like(norm), torch.empty_like(norm)
    extra = stats.new_empty((rows, 2))
    _quack_partials[(rows,)](
        logits,
        stats,
        indices,
        targets,
        extra,
        partials,
        gold,
        vocab,
        width,
        cap,
        tiles,
        pad,
        triton.next_power_of_2(pad),
        enable_fp_fusion=False,
    )
    cross_entropy_fwd_out(partials, targets, gold, loss, norm, None, None, -100)
    return torch.cat((loss.sum().view(1), extra.sum(0)))


def tile_head(x, weight, targets, vocab, cap, divisor):
    """Project once, then reuse the padded logit allocation for the adjoint before the dX GEMM."""
    logits = torch.nn.functional.linear(x, weight).contiguous()
    rows, width = logits.shape
    tile = 512
    tiles = triton.cdiv(vocab, tile)
    stats = torch.empty((rows, tiles, 3), device=x.device, dtype=torch.float32)
    indices = torch.empty((rows, tiles), device=x.device, dtype=torch.int32)
    metrics = torch.empty((rows, 3), device=x.device, dtype=torch.float32)
    norm = torch.empty(rows, device=x.device, dtype=torch.float32)
    _stats[(rows, tiles)](logits, stats, indices, vocab, width, cap, tiles, tile, enable_fp_fusion=False)
    if logits.is_cuda and inkling_mini.options.quack_head:
        totals = _quack_rows(logits, stats, indices, targets, vocab, cap, norm)
    else:
        _rows[(rows,)](
            logits,
            stats,
            indices,
            targets,
            metrics,
            norm,
            vocab,
            width,
            cap,
            tiles,
            triton.next_power_of_2(tiles),
            enable_fp_fusion=False,
        )
        totals = metrics.sum(0)
    _adjoint[(rows, triton.cdiv(width, tile))](
        logits, norm, targets, divisor, vocab, width, cap, tile, enable_fp_fusion=False
    )
    return (logits @ weight).to(x.dtype), totals
