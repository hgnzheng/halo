"""Chunked Gemma linear cross entropy on compact BF16 rows using Liger's in-place CE kernel."""

import torch
import triton
from torch.autograd.function import once_differentiable

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT


class CompactLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, target, softcap, chunk_const, mean, accuracy, token_scaling):
        from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel  # noqa: PLC0415 - optional Liger backend

        rows, hidden = x.shape
        vocab = weight.shape[0]
        inc = triton.cdiv(vocab, chunk_const * hidden)
        chunk = min(rows, triton.next_power_of_2(triton.cdiv(rows, inc)))
        # Only dW contracts over tokens. Reserve up to seven extra rows for
        # the tail without copying any valid logits or scoring padding.
        align = GEMM_ALIGNMENT if ctx.needs_input_grad[1] and x.dtype == torch.bfloat16 else 1
        logits = x.new_empty((triton.cdiv(chunk, align) * align, vocab))
        losses = x.new_empty(rows, dtype=torch.float32)
        correct = torch.empty_like(losses) if accuracy else None
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        for start in range(0, rows, chunk):
            ix = slice(start, min(start + chunk, rows))
            y = target[ix]
            z = logits[:y.numel()]
            torch.mm(x[ix], weight.T, out=z)
            if token_scaling:
                capped = z if softcap is None else (z / softcap).tanh() * softcap
                scale = capped.softmax(-1).gather(1, y[:, None])
                del capped
            liger_cross_entropy_kernel[(y.numel(),)](
                X_ptr=z, X_stride=vocab, Y_ptr=y, Y_stride=y.stride(0),
                weight_ptr=None, loss_ptr=losses[ix], z_loss_ptr=None, loss_stride=1,
                token_accuracy_ptr=correct[ix] if accuracy else None,
                token_accuracy_stride=int(accuracy), predicted_tokens_ptr=None, predicted_tokens_stride=0,
                n_cols=vocab, n_non_ignore=rows, sum_non_ignore_weight=rows, weight_sum=0.,
                ignore_index=-100, lse_square_scale=0., label_smoothing=0.,
                reduction="mean" if mean else "sum", softcap=softcap,
                RETURN_Z_LOSS=False, RETURN_TOKEN_ACCURACY=accuracy, RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False, HAS_SOFTCAPPING=softcap is not None, HAS_GRADIENTS=dx is not None or dw is not None,
                BLOCK_SIZE=min(32768, triton.next_power_of_2(vocab)), num_warps=32,
            )
            if token_scaling:
                losses[ix].mul_(scale.flatten())
                z.mul_(scale)
            if dx is not None:
                torch.mm(z, weight, out=dx[ix])
            if dw is not None:
                pad = -y.numel() % align
                block = x[ix]
                if pad:
                    block = torch.nn.functional.pad(block, (0, 0, 0, pad))
                    z = logits[:block.shape[0]]
                    z[y.numel():].zero_()
                # The first block overwrites the full bank. Never accumulate a previous tile's tail.
                if start == 0:
                    torch.mm(z.T, block, out=dw)
                else:
                    torch.addmm(dw, z.T, block, out=dw)
        ctx.save_for_backward(dx, dw)
        acc = correct.sum() / rows if accuracy else None
        if acc is not None:
            ctx.mark_non_differentiable(acc)
        return losses.sum(), acc

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, unused):
        dx, dw = ctx.saved_tensors
        # dW alone is 1.375 GiB on Gemma. Reuse private gradient buffers on
        # single-use backwards, and preserve their values for retain_graph.
        retain = torch._C._autograd._get_current_graph_task_keep_graph()
        ctx.maybe_clear_saved_tensors()
        if dx is not None:
            dx = dx.mul(grad) if retain else dx.mul_(grad)
        if dw is not None:
            dw = dw.mul(grad) if retain else dw.mul_(grad)
        return dx, dw, None, None, None, None, None, None
