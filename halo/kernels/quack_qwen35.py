"""Quack adapters for Qwen3.5 MoE's zero-centered RMSNorm and supervised language loss."""

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

from halo.env import env_flag


def quack_rmsnorm(x, weight, eps):
    """Preserve Qwen's FP32 offset and Quack's autograd wrapper, including shared head weights."""
    from quack.rmsnorm import rmsnorm  # noqa: PLC0415

    if weight.shape != (x.shape[-1],) or weight.device != x.device:
        raise ValueError("Quack requires a local Qwen RMSNorm weight matching the last dimension")
    return rmsnorm(x.contiguous(), weight.contiguous(), eps=eps, weight_offset=1.0)


class _ChunkPredictions(TorchFunctionMode):
    """Observe the eager Quack projection before CE overwrites its buffer with the logit gradient."""

    def __init__(self, vocab, count):
        self.vocab = vocab
        self.count = count
        self.predictions = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if func is torch.mm and output.shape[-1] == self.vocab and (kwargs or {}).get("out") is output:
            self.predictions.append(output.detach().argmax(-1))
        return output

    def accuracy(self, targets):
        if sum(p.numel() for p in self.predictions) != targets.numel():
            raise RuntimeError("Quack's chunk projection changed. Disable HALO_OPT_HF_QUACK_CE to use Liger.")
        # The alignment rows have target -100, so they can never count as a match.
        return (torch.cat(self.predictions) == targets).sum().float() / self.count


def quack_loss(hidden, weight, targets, num_items, accuracy, chunk_size):
    """Compute CE over the selected valid rows. Keep the original head for FSDP and AMP."""
    from quack.linear_cross_entropy import chunked_linear_cross_entropy  # noqa: PLC0415

    vocab, width = weight.shape
    if vocab == width or vocab % 8 or width % 8 or chunk_size < 8 or not weight.is_contiguous():
        raise ValueError("Quack needs a contiguous head with distinct, eight-aligned dimensions and >= 8 chunk rows")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("Quack requires integer targets")
    if hidden.is_cuda:
        amp = torch.is_autocast_enabled("cuda")
        dtype = torch.get_autocast_dtype("cuda") if amp else hidden.dtype
        if dtype != torch.bfloat16 or (not amp and weight.dtype != dtype):
            raise ValueError("Quack Qwen CE requires BF16 compute or BF16 CUDA autocast")
    torch._assert_async(((targets >= 0) & (targets < vocab)).all(), "Quack CE target outside vocabulary")
    count = targets.numel()
    padding = -count % 8
    if padding:
        hidden = F.pad(hidden, (0, 0, 0, padding))
        targets = F.pad(targets, (0, padding), value=-100)
    # Scaled-exp computes the loss from FP32 accumulators and never emits the BF16 logits.
    capture = _ChunkPredictions(vocab, count) if accuracy else nullcontext()
    with capture:
        loss = chunked_linear_cross_entropy(
            hidden,
            weight,
            targets,
            chunk_size=chunk_size - chunk_size % 8,
            ignore_index=-100,
            reduction="mean" if num_items is None else "sum",
            tuned=False,
            use_scaled_exp=False,
        )
    if num_items is not None:
        loss = loss / num_items
    return loss, capture.accuracy(targets) if accuracy else None


def warm_quack_loss(model):
    """Compile single-chunk, accumulating and final head-gradient GEMMs with a small token count."""
    if not env_flag("HALO_OPT_HF_QUACK_CE") or not getattr(model, "_halo_qwen35_flce_patched", False):
        return
    head = model.lm_head.weight
    if not head.is_cuda:
        return
    with torch.cuda.device(head.device), torch.autocast("cuda", dtype=torch.bfloat16):
        weight = torch.zeros(head.shape, device=head.device, dtype=torch.bfloat16, requires_grad=True)
        for rows in (8, 24):
            x = torch.zeros((rows, head.shape[1]), device=head.device, dtype=weight.dtype, requires_grad=True)
            targets = torch.zeros(rows, device=head.device, dtype=torch.int64)
            loss, _ = quack_loss(x, weight, targets, None, True, 8)
            torch.autograd.grad(loss, (x, weight))
