"""Lightning's single-group sigmoid router. The selection bias never enters the gate weights."""

import torch
import triton
import triton.language as tl

from halo.kernels.cuda_nvrtc.runtime import warmed


@triton.jit
def _select(Scores, Bias, Ids, Selected):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    scores = tl.load(Scores + row * 128 + col)
    rank = scores + tl.load(Bias + col)

    # Signed radix order preserves negative biases and makes each max a warp integer reduction.
    bits = rank.to(tl.int32, bitcast=True)
    keys = tl.where(rank != rank, 0x7FFFFFFF, tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits))
    active = keys
    for _ in tl.static_range(5):
        winner = tl.min(tl.where(active == tl.max(active), col, 128))
        active = tl.where(col == winner, -2147483648, active)
    cutoff = tl.max(active)

    # CUDA topk(sorted=False) emits strict winners, then the first ties, both in input order.
    # At most five strict winners, so the low three bits hold their prefix count.
    strict = keys > cutoff
    ties = keys == cutoff
    prefix = tl.cumsum(tl.where(strict, 1, tl.where(ties, 8, 0)), 0)
    tie_slot = (prefix >> 3) + tl.sum(strict.to(tl.int32)) - 1
    slot = tl.where(strict, (prefix & 7) - 1, tl.where(ties, tie_slot, 6))
    keep = slot < 6
    dest = row * 6 + slot
    tl.store(Ids + dest, col, keep)
    tl.store(Selected + dest, scores, keep)


@triton.jit
def _scatter_grad(Ids, Selected, Grad, DLogits):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    slot = tl.full((128,), 6, tl.int32)
    for i in tl.static_range(6):
        slot = tl.where(col == tl.load(Ids + row * 6 + i), i, slot)
    offset = row * 6 + slot
    p = tl.load(Selected + offset, slot < 6, 0.0)
    dp = tl.load(Grad + offset, slot < 6, 0.0)
    tl.store(DLogits + row * 128 + col, tl.where(slot < 6, dp * (1.0 - p) * p, 0.0))


class LightningRoute(torch.autograd.Function):
    """Return expert IDs and six unnormalized scores per row of FP32 logits."""

    @staticmethod
    def forward(ctx, logits, bias):
        rows = logits.size(0)
        indices = torch.empty((rows, 6), dtype=torch.long, device=logits.device)
        selected = logits.new_empty((rows, 6))
        # Use the same FP32 sigmoid as the native router so a near tie cannot flip on an exp approximation.
        module = warmed("moe", logits)
        if module is not None:
            module.launch("select_top6", (rows + 7) // 8, 256, (logits.sigmoid(), bias, indices, selected, rows))
        else:
            _select[(rows,)](logits.sigmoid(), bias, indices, selected, num_warps=1)
        ctx.save_for_backward(indices, selected)
        ctx.mark_non_differentiable(indices)
        return indices, selected

    @staticmethod
    def backward(ctx, _, grad):
        indices, selected = ctx.saved_tensors
        rows = indices.size(0)
        dlogits = selected.new_empty((rows, 128))
        _scatter_grad[(rows,)](indices, selected, grad.contiguous(), dlogits, num_warps=1)
        return dlogits, None
