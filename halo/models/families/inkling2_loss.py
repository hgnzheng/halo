"""Loss-only SFT for the Mini conditional-generation head."""

import functools
import logging

import torch
from torch.nn import functional as F

from halo.kernels import inkling_mini
from halo.kernels.inkling_chunked_head import FrozenHeadGraph, HeadTileReplay, LabelRows, chunked_head


def mini_loss(hidden, head, vocab, softcap, labels, shift_labels, num_items):
    from liger_kernel.transformers.functional import (  # noqa: PLC0415 - optional training backend
        liger_fused_linear_cross_entropy,
    )

    targets = F.pad(labels, (0, 1), value=-100)[..., 1:] if shift_labels is None else shift_labels
    if targets.shape != hidden.shape[:-1] or not 0 < vocab <= head.out_features:
        raise ValueError("Inkling FLCE needs one aligned target per hidden row and a valid unpadded vocabulary")
    targets = targets.to(hidden.device).reshape(-1).contiguous()
    if targets.dtype != torch.long:
        raise TypeError("Inkling SFT targets must be int64 class indices")
    torch._assert_async(
        ((targets == -100) | ((targets >= 0) & (targets < vocab))).all(), "target outside unpadded vocabulary"
    )
    # The stock head casts its GEMM result to float before tanh. Liger
    # loads those low-precision logits into fp32 registers for softcapping.
    result = liger_fused_linear_cross_entropy(
        hidden.reshape(-1, hidden.size(-1)).contiguous(),
        head.weight[:vocab],
        targets,
        softcap=softcap,
        ignore_index=-100,
        reduction="mean" if num_items is None else "sum",
        return_token_accuracy=True,
    )
    if num_items is None:
        # PyTorch's all-ignored mean is NaN with a zero input gradient.
        # Liger's accuracy already carries the same empty-denominator signal.
        loss = torch.where(result.token_accuracy.isnan(), float("nan"), result.loss)
    else:
        if isinstance(num_items, torch.Tensor):
            num_items = num_items.to(result.loss.device)
        # The stock dense CE zeros the adjoint for every ignored position, even
        # when the trainer supplies zero as the denominator for an empty batch.
        empty = result.token_accuracy.isnan()
        divisor = torch.where(empty, 1, num_items)
        loss = torch.where(empty & (num_items == 0), float("nan"), result.loss / divisor)
    return loss, result.token_accuracy.nan_to_num(nan=0.0)


@torch.no_grad()
def entropy_sum(hidden, weight, targets, softcap):
    # FLCE exposes loss and accuracy. Retain the SFT trainer's entropy metric
    # with a second frozen projection, bounded to 16M logits per tile.
    flat = hidden.reshape(-1, hidden.size(-1))
    rows = max(1, (16 * 1024 * 1024) // weight.size(0))
    total = flat.new_zeros((), dtype=torch.float32)
    for x, y in zip(flat.split(rows), targets.reshape(-1).split(rows), strict=True):
        logits = F.linear(x, weight).float()
        capped = (logits / softcap).tanh() * softcap
        entropy = capped.logsumexp(-1) - (capped.softmax(-1) * capped).sum(-1)
        total += entropy.masked_fill(y == -100, 0).sum()
    return total


def with_mini_loss(upstream, output_type):
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        requested = kwargs.pop("_halo_inkling_loss_only", False)
        head = self.lm_head
        if (
            not requested
            or args
            or not self.training
            or type(head) is not torch.nn.Linear
            or head.bias is not None
            or head.weight.requires_grad
            or "forward" in vars(head)
            or head._forward_hooks
            or head._forward_pre_hooks
            or kwargs.get("labels") is None
            or not kwargs["labels"].numel()
            or kwargs.get("use_token_scaling")
            or kwargs.get("output_router_logits")
            or kwargs.get("return_dict") is False
            or kwargs.get("skip_logits") is False
            or not isinstance(kwargs.get("logits_to_keep", 0), int)
            or kwargs.get("logits_to_keep", 0) != 0
        ):
            return upstream(self, *args, **kwargs)
        labels = kwargs.pop("labels")
        shifted = kwargs.pop("shift_labels", None)
        count = kwargs.pop("num_items_in_batch", None)
        for key in ("skip_logits", "logits_to_keep", "return_token_accuracy", "use_token_scaling"):
            kwargs.pop(key, None)
        targets = F.pad(labels, (0, 1), value=-100)[..., 1:] if shifted is None else shifted
        rows = None
        if inkling_mini.options.w8_chunked_head and not inkling_mini.options.static_head:
            rows = LabelRows(targets)
        outputs = self.model(**kwargs)
        hidden = outputs.last_hidden_state
        vocab = self.config.text_config.unpadded_vocab_size
        cap = self.logit_softcap.softcap
        if inkling_mini.options.w8_chunked_head:
            if not getattr(self, "_halo_logged_chunked_head", False):
                logging.getLogger(__name__).info("Inkling Wave 8 chunked frozen head active")
                self._halo_logged_chunked_head = True
            replay = None
            if inkling_mini.options.w13_head_graph and hidden.is_cuda and cap <= 40:
                replay = getattr(self, "_halo_head_tiles", None)
                if replay is None:
                    replay = FrozenHeadGraph() if inkling_mini.options.static_head else HeadTileReplay()
                    self._halo_head_tiles = replay
            # Smaller tiles bound the padding cost of short, sparsely labelled batches.
            tile = 256 if isinstance(replay, HeadTileReplay) and targets.numel() <= 2048 else 512
            chunk = min(targets.numel(), tile) if replay is not None else 128
            loss, accuracy, entropy = chunked_head(
                hidden, head.weight, targets, vocab, cap, count, replay=replay, chunk=chunk, rows=rows
            )
        else:
            loss, accuracy = mini_loss(hidden, head, vocab, cap, labels, shifted, count)
            entropy = entropy_sum(hidden, head.weight[:vocab], targets.to(hidden.device), cap)
        result = output_type(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        result.token_entropy_sum = entropy
        result.token_accuracy = accuracy
        return result

    return forward
