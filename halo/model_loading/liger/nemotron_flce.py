"""Install the completion-only fused head on an EP8 SFT model instance."""

from functools import partial, wraps

import torch

from halo.kernels import nemotron_quack
from halo.model_loading.liger.cross_entropy import build_lce_forward, fused_head_ce_sum
from halo.model_loading.liger.sum_head import sum_head
from halo.model_loading.liger.supervised_rows import shifted_targets


def completion_loss(model, transform, hidden, labels, shift_labels, kwargs):
    rows = hidden.reshape(-1, hidden.shape[-1])
    targets = shifted_targets(labels, shift_labels).reshape(-1)
    denominator = kwargs.get("num_items_in_batch")
    if not rows.shape[0]:
        # A mean over no targets has NaN value and zero CE gradients. Keep both
        # parameters connected on empty ranks, including a tied output weight.
        zero = rows.float().sum() + model.lm_head.weight.reshape(-1)[:0].float().sum()
        if denominator is None:
            return zero + float("nan"), zero.detach()
        denom = torch.as_tensor(denominator, device=zero.device)
        value = torch.where(denom == 0, float("nan"), 0.0)
        return zero + value, zero.detach()
    score = fused_head_ce_sum
    if rows.is_cuda and model.lm_head.bias is None and transform.softcap is None and nemotron_quack.enabled(rows):
        score = partial(nemotron_quack.head_sum, reference=fused_head_ce_sum)
    elif (
        rows.is_cuda
        and torch.version.hip is None
        and model.lm_head.bias is None
        and transform.softcap is None
        and rows.dtype == model.lm_head.weight.dtype == torch.bfloat16
        and rows.requires_grad
        and model.lm_head.weight.requires_grad
        and model.lm_head.weight.is_contiguous()
        and torch.is_grad_enabled()
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == torch.bfloat16)
        and torch.cuda.get_device_capability(rows.device)[0] >= 8
    ):
        score = sum_head
    loss_sum, predicted = score(model.lm_head, transform, rows, targets)
    valid = targets != -100
    count = valid.sum()
    correct = ((predicted.reshape(-1) == targets) & valid).sum()
    divisor = count if denominator is None else torch.as_tensor(denominator, device=rows.device)
    return loss_sum.float() / divisor, correct.float() / count.clamp_min(1)


def install_completion_head(model):
    original = model.forward
    fused = build_lce_forward(router_aux_loss_in_head=False, fp32_logits=True, completion_loss=completion_loss)

    @wraps(original)
    def forward(*args, **kwargs):
        if kwargs.pop("nemotron_completion_loss", False):
            kwargs.update(skip_logits=True, return_token_accuracy=True)
            return fused(model, *args, **kwargs)
        return original(*args, **kwargs)

    model.forward = forward
    model._nemotron_completion_loss = True
