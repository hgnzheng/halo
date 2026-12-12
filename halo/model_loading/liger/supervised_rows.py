"""Prepare the masked causal targets while the decoder runs."""

import logging
from collections import Counter, defaultdict, deque

import torch
import torch.nn.functional as F

stats = Counter()
_count_pool = defaultdict(lambda: deque(maxlen=4))
logger = logging.getLogger(__name__)


def shifted_targets(labels, shift_labels):
    if shift_labels is not None:
        return shift_labels
    return F.pad(labels, (0, 1), value=-100)[..., 1:]


def collate_with_rows(collator, features):
    """Select prediction positions on the CPU, after padding and packing."""
    batch = collator(features)
    labels, shifted = batch.get("labels"), batch.get("shift_labels")
    source = labels if shifted is None else shifted
    if source is not None and source.ndim == 2 and source.device.type == "cpu":
        valid = shifted_targets(labels, shifted).reshape(-1).ne(-100)
        batch["_nemotron_rows"] = valid.nonzero().flatten()
        mask = batch.get("attention_mask")
        if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.shape == source.shape:
            batch["_nemotron_unpadded"] = bool(mask.eq(1).all())
    return batch


def prepare_supervised_rows(labels, shift_labels):
    stats["requested"] += 1
    source = shift_labels if shift_labels is not None else labels
    if source is None or not source.is_cuda or source.ndim != 2 or torch.cuda.is_current_stream_capturing():
        return None
    targets = shifted_targets(labels, shift_labels).reshape(-1)
    mask = targets.ne(-100)
    indices = torch.nonzero_static(mask, size=mask.numel(), fill_value=0).flatten()
    try:
        count = _count_pool[source.device].pop()
    except IndexError:
        count = torch.empty((), dtype=torch.int64, pin_memory=True)
    count.copy_(mask.sum(), non_blocking=True)
    ready = torch.cuda.Event()
    ready.record()
    return targets, indices, count, ready


def compact_supervised_rows(hidden, labels, shift_labels, pending, *, allow_empty=False):
    if isinstance(pending, torch.Tensor):
        # The collator shifted within each row, so a last-column position
        # never indexes the next row's first label.
        source = labels if shift_labels is None else shift_labels
        if (
            hidden.device == source.device == pending.device
            and hidden.shape[:-1] == source.shape
            and (pending.numel() or allow_empty)
            and pending.numel() < source.numel()
        ):
            rows = hidden.reshape(-1, hidden.size(-1)).index_select(0, pending)
            positions = pending + 1 if shift_labels is None else pending
            return rows, None, source.reshape(-1).index_select(0, positions)
        return hidden, labels, shift_labels
    if pending is not None:
        targets, indices, count, ready = pending
        if hidden.device == targets.device and hidden.numel() // hidden.size(-1) == targets.numel():
            if not ready.query():
                stats["waits"] += 1
                ready.synchronize()
            kept = int(count)
            if count.is_pinned():
                _count_pool[hidden.device].append(count)
            stats["supervised"] += kept
            stats["targets"] += targets.numel()
            stats["completed"] += 1
            if stats["completed"] == 1:
                logger.info("Nemotron FLCE supervised rows %d/%d", kept, targets.numel())
            if (kept or allow_empty) and kept < targets.numel():
                rows = indices[:kept]
                return hidden.reshape(-1, hidden.size(-1)).index_select(0, rows), None, targets.index_select(0, rows)
    return hidden, labels, shift_labels
