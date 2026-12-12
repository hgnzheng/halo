"""Linear cross-entropy for compacted Qwen targets in the pinned Liger image."""

import torch
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from torch.autograd.function import once_differentiable


def _loss_in_place(logits, targets, loss, hits, count, mean):
    # A mean requires compact targets. With a supplied denominator we
    # request a sum, and Liger also accepts masked rows.
    vocab = logits.shape[1]
    liger_cross_entropy_kernel[(len(targets),)](
        X_ptr=logits,
        X_stride=vocab,
        Y_ptr=targets,
        Y_stride=1,
        weight_ptr=None,
        loss_ptr=loss,
        z_loss_ptr=None,
        loss_stride=1,
        token_accuracy_ptr=hits,
        token_accuracy_stride=int(hits is not None),
        predicted_tokens_ptr=None,
        predicted_tokens_stride=0,
        n_cols=vocab,
        n_non_ignore=count,
        sum_non_ignore_weight=count,
        weight_sum=0.0,
        ignore_index=-100,
        lse_square_scale=0.0,
        label_smoothing=0.0,
        reduction="mean" if mean else "sum",
        softcap=None,
        RETURN_Z_LOSS=False,
        RETURN_TOKEN_ACCURACY=hits is not None,
        RETURN_PREDICTED_TOKENS=False,
        HAS_WEIGHT=False,
        HAS_SOFTCAPPING=False,
        HAS_GRADIENTS=True,
        BLOCK_SIZE=min(32768, triton.next_power_of_2(vocab)),
        num_warps=32,
    )


class CompactLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, mean, accuracy, rows, masked=False):
        n = targets.numel()
        x, w = hidden.bfloat16(), weight.bfloat16()
        scratch = x.new_empty((min(rows, n), w.shape[0]))
        dx = torch.empty_like(hidden)
        dw = torch.empty_like(weight, dtype=torch.float32)
        losses = x.new_empty(n, dtype=torch.float32)
        if masked:
            if mean:
                raise ValueError("Masked rectangular loss requires an external denominator")
            # The Liger ignore branch writes zero logits and hits but skips loss_ptr.
            losses.zero_()
        hits = torch.empty_like(losses) if accuracy else None
        for start in range(0, n, rows):
            block = slice(start, min(n, start + rows))
            part = x[block]
            y = scratch[: len(part)]
            torch.mm(part, w.T, out=y)
            _loss_in_place(y, targets[block], losses[block], hits[block] if accuracy else None, n, mean)
            if dx.dtype == x.dtype:
                torch.mm(y, w, out=dx[block])
            else:
                dx[block].copy_(y @ w)
            # beta=0 avoids an entire vocabulary-sized zero fill on the first tile.
            torch.addmm(dw, y.T, part, beta=int(start != 0), out_dtype=torch.float32, out=dw)
        del scratch, y
        ctx.save_for_backward(dx, dw.to(weight.dtype))
        count = (targets != -100).sum().clamp_min_(1) if masked and accuracy else n
        hit_rate = hits.sum() / count if accuracy else None
        if accuracy:
            ctx.mark_non_differentiable(hit_rate)
        return losses.sum(), hit_rate

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _):
        # Keep the upstream scalar on device, including when its value happens to be one.
        dx, dw = ctx.saved_tensors
        return (dx * grad, dw * grad) + (None,) * (len(ctx.needs_input_grad) - 2)
