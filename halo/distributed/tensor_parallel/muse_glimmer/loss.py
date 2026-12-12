"""A TP vocabulary shard per rank at projection, a disjoint token block per rank at cross-entropy."""

from functools import lru_cache

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.distributed.grad_reduce import SumAcrossGroup, SumGradAcrossGroup
from halo.distributed.tensor_parallel.muse_glimmer.scores import score_or_replay
from halo.distributed.tensor_parallel.muse_glimmer.vocabulary import VocabularyLoss, streaming_head

PROJECTION_TILES = 4
SCORE_TILE = 512


@lru_cache(maxsize=1)
def _cuda_cross_entropy():
    try:
        from flash_attn.ops.triton.cross_entropy import cross_entropy_loss  # noqa: PLC0415 - optional CUDA backend
    except (ImportError, OSError):
        return None
    return cross_entropy_loss


def cross_entropy_rows(logits, labels):
    if logits.is_cuda and (kernel := _cuda_cross_entropy()) is not None:
        return kernel(logits, labels)[0]
    return F.cross_entropy(logits.float(), labels, reduction="none")


def target_rows(labels):
    """Compact in the data worker. Device-only batches keep a fixed row count to avoid a host read."""
    if labels.device.type != "cpu":
        return None
    valid = labels[:, 1:].reshape(-1).ne(-100)
    return torch.arange(valid.numel(), device=labels.device)[valid]


def collate_with_rows(collator, features):
    batch = collator(features)
    if "labels" in batch:
        labels = batch["labels"]
        batch["_muse_target_rows"] = target_rows(labels)
        # Resolve the FA2 all-ones test in the worker. Preserve the original
        # mask through token accounting and only elide it inside the text model.
        mask = batch.get("attention_mask")
        batch["_muse_unpadded"] = (
            mask is not None
            and mask.device.type == "cpu"
            and mask.shape == labels.shape
            and mask.ndim == 2
            and bool(mask.eq(1).all())
        )
    return batch


class _Exchange(torch.autograd.Function):
    """Equal splits along dimension zero. The inverse permutation exchanges the same blocks."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        result = torch.empty_like(x)
        dist.all_to_all_single(result, x.contiguous(), group=group)
        return result

    @staticmethod
    def backward(ctx, grad):
        return _Exchange.apply(grad.contiguous(), ctx.group), None


def score_tile(shard, target, rank, group, scale, cap, entropy_fn):
    rows, width = shard.shape[0] // 2, shard.shape[1]
    received = _Exchange.apply(shard, group)
    logits = received.view(2, rows, width).transpose(0, 1).reshape(rows, 2 * width)
    labels = target.narrow(0, rank * rows, rows)
    logits = ((logits * scale) / cap).tanh() * cap
    with torch.no_grad():
        valid = labels.ne(-100)
        correct = ((logits.argmax(-1) == labels) & valid).sum()
        entropy = (entropy_fn(logits) * valid).float().sum()
    loss = cross_entropy_rows(logits, labels).sum()
    return loss, correct, entropy


def _project_tiles(x, weight, group, tile):
    """Keep the next exchange in flight while scoring this tile.

    Reuse each read of the projection weights across up to four score
    tiles. The last exchange can overlap the next projection as well.
    """
    pending = None
    for block in x.split(PROJECTION_TILES * tile):
        for local in F.linear(block, weight).split(tile):
            received = torch.empty_like(local)
            work = dist.all_to_all_single(received, local, group=group, async_op=True)
            if pending is not None:
                handle, previous, source = pending
                handle.wait()
                yield previous
                del source
            pending = work, received, local
    work.wait()
    yield received


class _TiledLinearLoss(torch.autograd.Function):
    """Exchange the unscaled derivative back to its vocabulary owner once.

    Only the local BF16 derivative survives the forward. Both backward
    GEMMs still span all supervised rows, including the one padded pair
    in an empty batch. Keep the denominator outside this function.
    """

    @staticmethod
    def forward(ctx, x, weight, targets, rank, group, scale, cap, entropy_fn, tile, graph):
        derivative = x.new_empty((len(x), len(weight)))
        tiles = _project_tiles(x, weight, group, tile)
        totals = None
        pending = None
        for recv, labels, dest in zip(tiles, targets.split(tile), derivative.split(tile), strict=True):
            rows, width = len(labels) // 2, len(weight)
            target = labels.narrow(0, rank * rows, rows)
            loss, correct, entropy, grad = score_or_replay(
                recv.view(2, rows, width), target.contiguous(), scale, cap, entropy_fn, graph and len(labels) == tile
            )
            send = grad.view_as(dest)
            if pending is not None:
                pending[0].wait()
            pending = dist.all_to_all_single(dest, send, group=group, async_op=True), send
            values = loss, correct, entropy
            totals = values if totals is None else tuple(a + b for a, b in zip(totals, values, strict=True))
        pending[0].wait()
        ctx.group = group
        ctx.save_for_backward(x, weight, derivative)
        ctx.mark_non_differentiable(totals[1], totals[2])
        return totals

    @staticmethod
    def backward(ctx, dloss, _correct, _entropy):
        x, weight, derivative = ctx.saved_tensors
        grad = derivative * dloss
        dx = grad @ weight
        reduction = dist.all_reduce(dx, group=ctx.group, async_op=True)
        dw = grad.T @ x
        reduction.wait()
        return dx, dw, *([None] * 8)


def head_loss(hidden, weight, prepared, scale, cap, denominator, entropy_fn, *, tile=SCORE_TILE, stream=False):
    # Root FSDP pre-forward restores the original TP placement, including on backward replay.
    mesh = weight.device_mesh
    if mesh.ndim != 1 or mesh.size() != 2 or not weight.placements[0].is_shard(0):
        raise RuntimeError("Muse loss requires the unsharded DP unit and a two-way vocabulary shard")
    group, rank = mesh.get_group(), mesh.get_local_rank()
    weight = weight.to_local()
    targets, index = prepared
    x = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    if index is None:
        # Keep ignored rows in the projection. Both loss kernels mask their gradients and metrics.
        n = targets.ne(-100).sum()
    else:
        n = index.numel()
        # The worker emits strictly increasing indices, so a complete selection is the identity.
        if n != targets.numel():
            x = x.index_select(0, index)
            targets = targets.index_select(0, index)
    # Even an empty local mean builds the native zero-gradient path to the head and backbone.
    pad = 2 if len(x) == 0 else len(x) % 2
    if pad:
        x = F.pad(x, (0, 0, 0, pad))
        targets = F.pad(targets, (0, pad), value=-100)
    if tile <= 0 or tile % 2:
        raise ValueError("TP2 vocabulary tiles must have a positive even size")
    if (
        (stream or streaming_head(hidden.numel() // hidden.size(-1)))
        and x.dtype == weight.dtype == torch.bfloat16
        and targets.dtype in (torch.int32, torch.int64)
        and tile == SCORE_TILE
    ):
        # Each rank already holds the complete loss after the row-statistics gather.
        loss, correct, entropy = VocabularyLoss.apply(x, weight, targets, rank, group, scale, cap)
        return loss / (n if denominator is None else denominator), correct, entropy, n
    if (
        x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and weight.size(0) == 101024
        and weight.size(1) == 6656
        and targets.dtype in (torch.int32, torch.int64)
        and tile == SCORE_TILE
    ):
        # Reserve score graph storage only when the local targets fit one projection block.
        graph = len(x) <= PROJECTION_TILES * tile
        totals = _TiledLinearLoss.apply(x, weight, targets, rank, group, scale, cap, entropy_fn, tile, graph)
    else:
        x = SumGradAcrossGroup.apply(x, group)
        totals = None
        # A single projection gives backward one weight-gradient GEMM across all supervised rows.
        shards = F.linear(x, weight).split(tile)
        for shard, labels in zip(shards, targets.split(tile), strict=True):
            args = (shard, labels, rank, group, scale, cap, entropy_fn)
            if x.size(0) > tile:
                values = checkpoint(score_tile, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                values = score_tile(*args)
            totals = values if totals is None else tuple(a + b for a, b in zip(totals, values, strict=True))
    # All TP partners report the same scalar. Its derivative to each partial sum is one.
    loss, correct, entropy = SumAcrossGroup.apply(torch.stack(totals), group).unbind()
    return loss / (n if denominator is None else denominator), correct.detach(), entropy.detach(), n
