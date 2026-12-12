"""Streaming top-1 and entropy diagnostics on the shifted, strided SFT logits."""

import torch
import triton
import triton.language as tl

from halo.env import env_flag


@triton.jit
def _metric_tiles(
    logits,
    labels,
    maxima,
    masses,
    moments,
    winners,
    fallback,
    sequence,
    vocab: tl.constexpr,
    batch_stride,
    time_stride,
    label_batch_stride,
    label_time_stride,
    ignore: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    batch, pos = row // sequence, row % sequence
    label = tl.load(labels + batch * label_batch_stride + pos * label_time_stride)
    idx = tile * WIDTH + tl.arange(0, WIDTH)
    z = tl.load(logits + batch * batch_stride + pos * time_stride + idx, idx < vocab, other=-float("inf"))
    # TRL multiplies by the label mask *after* entropy. Even an ignored NaN
    # can therefore make the numerator NaN. Inspect ignored tiles too.
    # Large offsets can also expose cancellation in log(Z) - E[z] in fp32.
    if tl.max(((idx < vocab) & ((z != z) | (tl.abs(z) > 128.0))).to(tl.int32), 0):
        tl.atomic_or(fallback, 1)
    maximum, mass, moment, winner = 0.0, 1.0, 0.0, 0
    if label != ignore:
        maximum = tl.max(z, 0)
        delta = z - maximum
        exp_delta = tl.exp(delta)
        mass = tl.sum(exp_delta, 0)
        moment = tl.sum(exp_delta * tl.where(idx < vocab, delta, 0.0), 0)
        winner = tl.min(tl.where((idx < vocab) & (z == maximum), idx, vocab), 0)
    off = row * tl.num_programs(1) + tile
    tl.store(maxima + off, maximum)
    tl.store(masses + off, mass)
    tl.store(moments + off, moment)
    tl.store(winners + off, winner)


@triton.jit
def _metric_rows(
    labels,
    maxima,
    masses,
    moments,
    winners,
    entropies,
    correct,
    sequence,
    label_batch_stride,
    label_time_stride,
    tiles: tl.constexpr,
    vocab: tl.constexpr,
    ignore: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch, pos = row // sequence, row % sequence
    label = tl.load(labels + batch * label_batch_stride + pos * label_time_stride)
    entropy, hit = 0.0, False
    if label != ignore:
        idx = tl.arange(0, WIDTH)
        offsets = row * tiles + idx
        m = tl.load(maxima + offsets, idx < tiles, other=-float("inf"))
        mass = tl.load(masses + offsets, idx < tiles, other=0.0)
        moment = tl.load(moments + offsets, idx < tiles, other=0.0)
        winner = tl.load(winners + offsets, idx < tiles, other=vocab)
        delta = m - tl.max(m, 0)
        scale = tl.exp(delta)
        total = tl.sum(mass * scale, 0)
        entropy = tl.log(total) - tl.sum(scale * (moment + mass * tl.where(idx < tiles, delta, 0.0)), 0) / total
        hit = tl.min(tl.where(delta == 0, winner, vocab), 0) == label
    tl.store(entropies + row, entropy)
    tl.store(correct + row, hit)


def fused_sft_metrics(logits: torch.Tensor, labels: torch.Tensor, ignore: int):
    """Return entropy and correct-count sums, or None for TRL's native path."""
    if not (
        env_flag("HALO_OPT_FUSED_SFT_METRICS", True)
        and logits.is_cuda
        and torch.version.cuda is not None
        and logits.device == labels.device
        and logits.dtype == torch.float32
        and labels.dtype in (torch.int32, torch.int64)
        and logits.layout == labels.layout == torch.strided
        and logits.ndim == 3
        and logits.shape[:2] == labels.shape
        and logits.stride(2) == 1
        and labels.numel() > 0
        and 1 <= logits.shape[2] <= 1048576
    ):
        return None
    _, sequence, vocab = logits.shape
    rows, width = labels.numel(), 1024
    tiles = triton.cdiv(vocab, width)
    maxima, masses, moments = logits.new_empty((3, rows, tiles)).unbind()
    winners = torch.empty_like(maxima, dtype=torch.int32)
    fallback = torch.zeros((), dtype=torch.int32, device=logits.device)
    with torch.cuda.device(logits.device):
        _metric_tiles[(rows, tiles)](
            logits,
            labels,
            maxima,
            masses,
            moments,
            winners,
            fallback,
            sequence,
            vocab,
            *logits.stride()[:2],
            *labels.stride(),
            ignore,
            width,
        )
        if fallback.item():
            return None
        entropies = logits.new_empty(rows)
        correct = torch.empty_like(entropies, dtype=torch.bool)
        _metric_rows[(rows,)](
            labels,
            maxima,
            masses,
            moments,
            winners,
            entropies,
            correct,
            sequence,
            *labels.stride(),
            tiles,
            vocab,
            ignore,
            triton.next_power_of_2(tiles),
        )
    return entropies.sum(), correct.sum()
