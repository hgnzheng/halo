"""Bias-free BF16 training with Liger's sum reduction and predicted tokens."""

import torch
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE
from liger_kernel.ops.utils import element_mul_kernel


class SumHead(torch.autograd.Function):
    """Keep Liger's chunk boundaries and FP32 weight accumulation. The sum
    reduction never divides by the number of targets. Its two count arguments
    are unused, even in a chunk containing ignored labels."""

    @staticmethod
    def forward(ctx, x, weight, targets):
        rows, width = x.shape
        vocab = weight.shape[0]
        chunk = min(rows, triton.next_power_of_2(triton.cdiv(rows, triton.cdiv(vocab, width))))
        dx = torch.empty_like(x)
        dw = torch.zeros_like(weight, dtype=torch.float32)
        losses = x.new_zeros(rows, dtype=torch.float32)
        predicted = targets.new_full((rows,), -1, dtype=torch.long)
        storage = x.new_empty(chunk, vocab)
        for start in range(0, rows, chunk):
            part = slice(start, start + chunk)
            inputs = x[part]
            logits = storage[: len(inputs)]
            torch.mm(inputs, weight.T, out=logits)
            liger_cross_entropy_kernel[(len(inputs),)](
                X_ptr=logits,
                X_stride=vocab,
                Y_ptr=targets[part],
                Y_stride=1,
                weight_ptr=None,
                loss_ptr=losses[part],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=None,
                token_accuracy_stride=0,
                predicted_tokens_ptr=predicted[part],
                predicted_tokens_stride=1,
                n_cols=vocab,
                n_non_ignore=rows,
                sum_non_ignore_weight=rows,
                weight_sum=0.0,
                ignore_index=-100,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="sum",
                softcap=None,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=True,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=False,
                HAS_GRADIENTS=True,
                BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
                num_warps=32,
            )
            torch.mm(logits, weight, out=dx[part])
            if x.is_cuda:
                torch.addmm(dw, logits.T, inputs, out_dtype=torch.float32, out=dw)
            else:
                # The CPU interpreter uses Liger's portable accumulation.
                dw.add_(torch.mm(logits.T, inputs).float())
        del logits, storage
        ctx.save_for_backward(dx, dw.to(weight.dtype))
        ctx.set_materialize_grads(False)
        return losses.sum(), predicted

    @staticmethod
    def backward(ctx, grad, _):
        # The scalar is already on device. Avoid the host test for a unit
        # gradient. Multiplication by one is exact for finite BF16 inputs.
        dx, dw = ctx.saved_tensors
        width = dx.shape[1]
        for g in (dx, dw):
            element_mul_kernel[(len(g),)](
                g,
                g.stride(0),
                grad,
                width,
                BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(width)),
                num_warps=32,
            )
        return dx, dw, None


def sum_head(head, transform, rows, targets):
    weight, _ = transform.kept_rows(head.weight, head.bias)
    x = transform.scale_hidden(rows)
    if transform.logit_scale is not None:
        x = x * transform.logit_scale
    return SumHead.apply(x.contiguous(), weight, targets.contiguous())
