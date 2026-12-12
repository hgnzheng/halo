"""Softcapped TP2 cross-entropy with one local projection tile and no saved logit plane."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.distributed.tensor_parallel.muse_glimmer.pointwise import round_bf16
from halo.kernels.fp32_matmul import mm_fp32

VOCAB_TILE = 8192
GRAD_TILE = 1024
ROW_TILE = 16384


def streaming_head(tokens):
    return tokens > 4096


def head_workspace(tokens, hidden, vocab):
    """Bytes beyond the common BF16 head weight and its gradient, assuming all tokens have targets."""
    width = min(VOCAB_TILE, vocab // 2)
    tile = 2 * min(tokens, ROW_TILE) * width
    # Input, FP32 partial and BF16 final input gradient, one FP32 weight gradient slab.
    products = 8 * tokens * hidden + 4 * hidden * width
    # Local and gathered statistics, their reductions, shifted labels and indices.
    stats = 4 * tokens * (10 * triton.cdiv(vocab // 2, width) + 64)
    return products + tile + stats


@triton.jit(do_not_specialize=["offset"], do_not_specialize_on_alignment=["stats", "dloss"])
def _vocabulary(
    raw,
    labels,
    stats,
    dloss,
    offset,
    WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
    CAP: tl.constexpr,
    BACK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    address = raw + row * WIDTH + cols
    target = tl.load(labels + row)
    z = tl.load(address, cols < WIDTH, 0).to(tl.float32)
    # Keep the same BF16 boundaries as the separate head operations.
    scaled = round_bf16(z * SCALE).to(tl.float32)
    arg = round_bf16(scaled / CAP).to(tl.float32)
    t = round_bf16(tanh(arg)).to(tl.float32)
    logits = round_bf16(t * CAP).to(tl.float32)
    hit = (cols < WIDTH) & (cols + offset == target)
    if BACK:
        maximum = tl.load(stats + row * 2)
        total = tl.load(stats + row * 2 + 1)
        grad = tl.exp(logits - maximum) / total - hit.to(tl.float32)
        grad = round_bf16(grad).to(tl.float32)
        grad = round_bf16(grad * CAP).to(tl.float32)
        grad = round_bf16(grad * (1.0 - t * t)).to(tl.float32)
        grad = round_bf16(grad / CAP).to(tl.float32)
        grad = round_bf16(grad * SCALE).to(tl.float32)
        tl.store(address, round_bf16(tl.where(target == -100, 0.0, grad * tl.load(dloss))), cols < WIDTH)
    else:
        peak, index = tl.max(tl.where(cols < WIDTH, logits, -float("inf")), 0, return_indices=True)
        mass = tl.where(cols < WIDTH, tl.exp(logits - peak), 0.0)
        out = stats + row * 5
        tl.store(out, peak)
        tl.store(out + 1, tl.sum(mass, 0))
        tl.store(out + 2, tl.sum(mass * logits, 0))
        tl.store(out + 3, tl.sum(tl.where(hit, logits, 0.0), 0))
        tl.store(out + 4, index + offset)


def _score(raw, labels, stats, scale, cap, offset, dloss=None):
    if raw.is_cuda:
        # The derivative has no row reduction and can use several thread blocks per row.
        columns = VOCAB_TILE if dloss is None else GRAD_TILE
        _vocabulary[(len(raw), triton.cdiv(raw.size(1), columns))](
            raw,
            labels,
            stats,
            stats if dloss is None else dloss,
            offset,
            raw.size(1),
            scale,
            cap,
            dloss is not None,
            columns,
            num_warps=8,
            enable_fp_fusion=False,
        )
        return
    t = (raw * scale / cap).tanh()
    logits = (t * cap).float()
    hit = labels[:, None] == torch.arange(offset, offset + raw.size(1), device=labels.device)
    if dloss is None:
        peak, index = logits.max(-1)
        mass = (logits - peak[:, None]).exp()
        target = torch.where(hit, logits, 0.0).sum(-1)
        stats.copy_(torch.stack((peak, mass.sum(-1), (mass * logits).sum(-1), target, index + offset), dim=1))
    else:
        p = (logits - stats[:, :1]).exp() / stats[:, 1:]
        grad = (p - hit.float()).to(raw.dtype)
        grad = torch.ops.aten.tanh_backward(grad.mul_(cap), t).div_(cap).mul_(scale)
        raw.copy_((grad * dloss).masked_fill_(labels[:, None] == -100, 0))


def _merge(parts):
    # Blocks and ranks both arrive in vocabulary order. max picks the first index on a tie.
    peak, mass, weighted, target, index = parts.unbind(-1)
    maximum, winner = peak.max(0)
    adjust = (peak - maximum).exp_()
    prediction = index.gather(0, winner[None]).squeeze(0)
    return torch.stack((maximum, (mass * adjust).sum(0), (weighted * adjust).sum(0), target.sum(0), prediction), dim=1)


class VocabularyLoss(torch.autograd.Function):
    """Gather five row statistics across TP2. Rebuild each local logit tile once for both gradients."""

    @staticmethod
    def forward(ctx, x, weight, labels, rank, group, scale, cap):
        torch._assert_async(
            ((labels == -100) | ((labels >= 0) & (labels < 2 * len(weight)))).all(),
            "Target outside the TP2 vocabulary",
        )
        parts = x.new_empty((triton.cdiv(len(weight), VOCAB_TILE), len(x), 5), dtype=torch.float32)
        for i, w in enumerate(weight.split(VOCAB_TILE)):
            offset = rank * len(weight) + i * VOCAB_TILE
            for rows, y, out in zip(x.split(ROW_TILE), labels.split(ROW_TILE), parts[i].split(ROW_TILE), strict=True):
                _score(F.linear(rows, w), y, out, scale, cap, offset)
        gathered = parts.new_empty((2 * len(x), 5))
        dist.all_gather_into_tensor(gathered, _merge(parts), group=group)
        global_stats = _merge(gathered.view(2, len(x), 5))
        maximum, mass, weighted, target, prediction = global_stats.unbind(-1)
        # Subtract the target before adding a potentially small log mass.
        # Backward reuses the sum directly to avoid exponentiating a rounded log.
        log_mass = mass.log()
        valid = labels.ne(-100)
        loss = torch.where(valid, (maximum - target) + log_mass, 0.0).sum()
        correct = (valid & labels.eq(prediction)).sum()
        entropy = torch.where(valid, (maximum - weighted / mass) + log_mass, 0.0).sum()
        ctx.group, ctx.rank, ctx.scale, ctx.cap = group, rank, scale, cap
        ctx.save_for_backward(x, weight, labels, global_stats[:, :2].contiguous())
        ctx.mark_non_differentiable(correct, entropy)
        return loss, correct, entropy

    @staticmethod
    def backward(ctx, dloss, _correct, _entropy):
        x, weight, labels, stats = ctx.saved_tensors
        dx = torch.zeros_like(x, dtype=torch.float32)
        dw = torch.empty_like(weight)
        for i, w in enumerate(weight.split(VOCAB_TILE)):
            offset = ctx.rank * len(weight) + i * VOCAB_TILE
            dest = dw.narrow(0, i * VOCAB_TILE, len(w))
            partial = None
            for start in range(0, len(x), ROW_TILE):
                block = slice(start, start + ROW_TILE)
                rows = x[block]
                grad = F.linear(rows, w)
                _score(grad, labels[block], stats[block], ctx.scale, ctx.cap, offset, dloss)
                mm_fp32(grad, w, out=dx[block])
                if len(x) <= ROW_TILE:
                    torch.mm(grad.T, rows, out=dest)
                else:
                    partial = mm_fp32(grad.T, rows, out=partial)
                del grad
            if partial is not None:
                dest.copy_(partial)
                del partial
        dx = dx.to(x.dtype)
        dist.all_reduce(dx, group=ctx.group)
        return dx, dw, None, None, None, None, None
