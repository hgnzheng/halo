"""Count scored Gemma targets and detect unpadded text on the host before each rank transfers its batch."""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX


@dataclass
class CountGemmaTargets:
    collator: Callable

    def __call__(self, examples):
        batch = self.collator(examples)
        target = batch.get("shift_labels")
        if target is None and batch.get("labels") is not None:
            target = batch["labels"][..., 1:]
        if target is not None and target.device.type == "cpu":
            batch["_halo_gemma4_target_count"] = int((target != LABEL_IGNORE_INDEX).sum())
        mask = batch.get("attention_mask")
        if (
            batch.get("position_ids") is None
            and isinstance(mask, torch.Tensor)
            and mask.ndim == 2
            and mask.device.type == "cpu"
            and bool(mask.all())
        ):
            batch["_halo_gemma4_unpadded"] = True
        return batch
