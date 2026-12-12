"""Opt-in Qwen3.5 MoE multimodal fused loss; target transformers 5.24.1."""

from __future__ import annotations

import importlib
from typing import NamedTuple

import torch
import torch.nn as nn
from liger_kernel.transformers.model.loss_utils import fixed_fused_linear_cross_entropy, unpack_cross_entropy_result
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_flag
from halo.kernels.quack_qwen35 import quack_loss, warm_quack_loss
from halo.model_loading.liger.compact_loss import CompactLoss
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup

# Bound the compact path's int64 row index staging buffer.
_INDEX_BUDGET = 64 << 10


def _plain_head(head) -> bool:
    # Only native FSDP hooks may be bypassed by its registered loss method.
    pre_hooks, post_hooks = set(), set()
    plain_linear = type(head) is nn.Linear
    adapter = getattr(head, "_halo_loss_adapter", None)
    if adapter is not None:
        plain_linear = True
        pre_hooks = {adapter[0]}
        post_hooks = {adapter[1]}
    return (
        plain_linear
        and "forward" not in head.__dict__
        and head.bias is None
        and set(head._forward_hooks) == post_hooks
        and set(head._forward_pre_hooks) == pre_hooks
        and not head._backward_hooks
        and not head._backward_pre_hooks
    )


def _chunk_mem_const(rows: int, width: int, vocab: int, *, max_rows: int = 1024) -> int:
    """Largest Liger budget whose rounded chunk fits ``max_rows`` and int32 indexing."""
    limit = min(max_rows, (2**31 - 2) // vocab)

    def chunk_size(budget):
        factor = (vocab + budget * width - 1) // (budget * width)
        count = (rows + factor - 1) // factor
        return min(rows, 1 << (count - 1).bit_length())

    if rows <= 0 or limit <= 0 or chunk_size(1) > limit:
        raise ValueError("Qwen FLCE cannot bound this shape with Liger's chunk budget")
    low, high = 1, (vocab + width - 1) // width
    while low < high:
        middle = (low + high + 1) // 2
        if chunk_size(middle) <= limit:
            low = middle
        else:
            high = middle - 1
    return low


class _PendingRows(NamedTuple):
    indices: torch.Tensor
    count: torch.Tensor
    ready: torch.cuda.Event
    source_version: int
    targets: torch.Tensor

    def resolve(self, source, device):
        if self.indices.device != device or source._version != self.source_version or not self.ready.query():
            return None
        # count is pinned CPU memory. The event follows its async device copy.
        return self.indices.narrow(0, 0, int(self.count))


def _start_valid_rows(labels, shift_labels):
    source = labels if shift_labels is None else shift_labels
    if (
        type(source) is not torch.Tensor or source.device.type != "cuda" or source.dtype != torch.int64
        or source.ndim not in (1, 2) or not 0 < source.nbytes <= _INDEX_BUDGET or source.is_inference()
    ):
        return None
    with torch.cuda.device(source.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        version = source._version
        if shift_labels is None:
            shift_labels = nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
        targets = shift_labels.reshape(-1)
        mask = targets != -100
        indices = torch.nonzero_static(mask, size=mask.numel(), fill_value=0).reshape(-1)
        count = torch.empty((), device="cpu", dtype=torch.int64, pin_memory=True)
        count.copy_(mask.sum(dtype=torch.int64), non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        return _PendingRows(indices, count, ready, version, targets)


def _divide_masked_loss(loss, count):
    # The empty mean is undefined, but its all-masked gradients must stay zero.
    safe = count.clamp_min(1) if torch.is_tensor(count) else max(count, 1)
    return loss / safe + loss.new_zeros(()) / count


def _fused_loss(hidden, weight, labels, shift_labels, num_items, accuracy, token_scaling, valid=None):
    if shift_labels is None:
        shift_labels = nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    if hidden.shape[-1] != weight.shape[-1]:
        raise ValueError("Qwen FLCE hidden width must match lm_head weight")
    hidden = hidden.reshape(-1, weight.shape[-1])
    targets = shift_labels.reshape(-1).to(hidden.device)
    if targets.numel() != hidden.shape[0]:
        raise ValueError("Qwen FLCE requires one shifted target per hidden-state row")
    if torch.is_tensor(num_items):
        num_items = num_items.to(hidden.device)
    if (
        valid is None and env_flag("HALO_OPT_HF_DEFER_METRICS") and env_flag("HALO_OPT_HF_COMPACT_LOSS")
        and num_items is not None and not token_scaling and not env_flag("HALO_OPT_HF_QUACK_CE")
        and 0 < targets.nbytes <= _INDEX_BUDGET and targets.dtype == torch.int64 and targets.is_contiguous()
        and hidden.is_cuda and hidden.requires_grad and weight.requires_grad and weight.is_contiguous()
        and torch.is_grad_enabled() and (
            (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
            or (not torch.is_autocast_enabled("cuda") and hidden.dtype == weight.dtype == torch.bfloat16)
        )
    ):
        # The trainer already supplies a device denominator. Keep the full
        # rectangular row count, and let Liger zero masked derivatives.
        loss, acc = CompactLoss.apply(hidden, weight, targets, False, accuracy, 1024, True)
        return _divide_masked_loss(loss, num_items), acc
    if valid is None:
        valid = (targets != -100).nonzero(as_tuple=False).flatten()
    if valid.numel() == 0:
        # Preserve both parameter paths, including FSDP backward hooks. HF mean
        # CE on no targets is NaN; sum / a positive supplied count is zero.
        loss = hidden.sum().float() * 0 + weight[:1, :1].sum().float() * 0
        # Keep an undefined mean off the gradient path when the denominator is zero.
        loss = loss + (float("nan") if num_items is None else loss.new_zeros(()) / num_items)
        acc = hidden.new_zeros((), dtype=torch.float32) if accuracy else None
        return loss, acc
    n_valid = int(valid.numel())
    # For large index buffers use the lower-memory gradient path and halve the tile height.
    large_seq = valid.nbytes > _INDEX_BUDGET
    limit = min(512 if large_seq else 1024, (2**31 - 2) // weight.shape[0])
    hidden = hidden.index_select(0, valid)
    targets = targets.index_select(0, valid)
    if env_flag("HALO_OPT_HF_QUACK_CE"):
        if token_scaling:
            raise ValueError("Quack CE does not support DFT token scaling. Disable HALO_OPT_HF_QUACK_CE.")
        return quack_loss(hidden, weight, targets, num_items, accuracy, limit)
    if (
        env_flag("HALO_OPT_HF_COMPACT_LOSS")
        and hidden.is_cuda and hidden.requires_grad and weight.requires_grad and torch.is_grad_enabled()
        and not token_scaling and not large_seq and weight.is_contiguous()
        and targets.dtype == torch.int64 and targets.is_contiguous()
        and (
            (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16)
            or (not torch.is_autocast_enabled("cuda") and hidden.dtype == weight.dtype == torch.bfloat16)
        )
    ):
        # Match Liger's projection sizes and FP32 accumulation order.
        vocab, width = weight.shape
        budget = _chunk_mem_const(n_valid, width, vocab, max_rows=limit)
        factor = (vocab + budget * width - 1) // (budget * width)
        rows = min(n_valid, 1 << ((n_valid - 1) // factor).bit_length())
        loss, acc = CompactLoss.apply(hidden, weight, targets, num_items is None, accuracy, rows)
        return (loss if num_items is None else loss / num_items), acc
    result = fixed_fused_linear_cross_entropy(
        hidden,
        weight,
        targets,
        ignore_index=-100,
        num_items_in_batch=num_items,
        accum_dtype=None if large_seq else torch.float32,
        return_token_accuracy=accuracy,
        use_token_scaling=token_scaling,
        chunk_mem_const=_chunk_mem_const(n_valid, weight.shape[1], weight.shape[0], max_rows=limit),
    )
    loss, _, acc, _ = unpack_cross_entropy_result(result)
    return loss, acc


def _head_loss_forward(head, hidden, labels, shift_labels, num_items, accuracy, token_scaling, valid=None):
    return _fused_loss(hidden, head.weight, labels, shift_labels, num_items, accuracy, token_scaling, valid)


def _head_loss(head, hidden, labels, shift_labels, num_items, accuracy, token_scaling, valid=None):
    adapter = getattr(head, "_halo_loss_adapter", None)
    if adapter is not None:
        if "_halo_fused_loss" not in head.__dict__:
            head._halo_fused_loss = _head_loss_forward.__get__(head, type(head))
            adapter[3](head, "_halo_fused_loss")
        return head._halo_fused_loss(hidden, labels, shift_labels, num_items, accuracy, token_scaling, valid)
    return _head_loss_forward(head, hidden, labels, shift_labels, num_items, accuracy, token_scaling, valid)


def patch_qwen3_5_moe_multimodal_flce() -> bool:
    modeling = importlib.import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    owner = modeling.Qwen3_5MoeForConditionalGeneration
    if env_flag("HALO_OPT_HF_QUACK_CE"):
        register_kernel_warmup(warm_quack_loss)
    if getattr(owner, "_halo_qwen35_flce_patched", False):
        return True
    original = owner.forward

    @can_return_tuple
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        output_router_logits=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        skip_logits=None,
        **kwargs,
    ):
        # can_return_tuple consumes return_dict before this body, including the
        # explicit value passed by PEFT. Never send duplicate return_dict kwargs.
        call = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "cache": cache,
            "inputs_embeds": inputs_embeds,
            "pixel_values": pixel_values,
            "pixel_values_videos": pixel_values_videos,
            "image_grid_thw": image_grid_thw,
            "video_grid_thw": video_grid_thw,
            "mm_token_type_ids": mm_token_type_ids,
            "mm_encoder_outputs": mm_encoder_outputs,
            "output_router_logits": output_router_logits,
        }
        shift_labels = kwargs.pop("shift_labels", None)
        num_items = kwargs.pop("num_items_in_batch", None)
        accuracy = bool(kwargs.pop("return_token_accuracy", True))
        token_scaling = bool(kwargs.pop("use_token_scaling", False))
        loss_kwargs = dict(kwargs)
        if shift_labels is not None:
            loss_kwargs["shift_labels"] = shift_labels
        if num_items is not None:
            loss_kwargs["num_items_in_batch"] = num_items
        want_skip = self.training if skip_logits is None else skip_logits
        full_sequence = isinstance(logits_to_keep, int) and logits_to_keep == 0
        head = self.lm_head
        if not (
            labels is not None
            and want_skip
            and full_sequence
            and _plain_head(head)
            and head.weight.is_cuda
            and head.weight.shape == (self.config.text_config.vocab_size, self.config.text_config.hidden_size)
            and kwargs.get("ignore_index", -100) == -100
        ):
            return original(
                self, labels=labels, logits_to_keep=logits_to_keep, return_dict=True, **call, **loss_kwargs
            )
        cfg = self.config.text_config
        call["output_router_logits"] = (
            cfg.output_router_logits if output_router_logits is None else output_router_logits
        )
        # Force structured backbone output once. Its decorator consumes the kwarg
        # before image/video feature extraction forwards its remaining kwargs.
        pending = None
        # Count valid rows while the decoder runs. A late copy takes the masked path
        # with the trainer's device denominator, without waiting for the count.
        if env_flag("HALO_OPT_QWEN35_ASYNC_LOSS_ROWS", True):
            pending = _start_valid_rows(labels, shift_labels)
        outputs = self.model(**call, return_dict=True, **kwargs)
        hidden = outputs.last_hidden_state
        amp = torch.is_autocast_enabled("cuda")
        compute_dtype = torch.get_autocast_dtype("cuda") if amp else hidden.dtype
        mixed_ok = amp and compute_dtype in (torch.bfloat16, torch.float16)
        supported = (torch.float16, torch.bfloat16, torch.float32)
        weight_dtype = head.weight.dtype
        if (adapter := getattr(head, "_halo_loss_adapter", None)) is not None:
            weight_dtype = adapter[2] or weight_dtype
        dtype_ok = (
            hidden.dtype in supported
            and weight_dtype in supported
            and (hidden.dtype == weight_dtype or mixed_ok)
        )
        # Liger 0.8.4 gates weight gradients on hidden.requires_grad too.
        grad_ok = not (torch.is_grad_enabled() and head.weight.requires_grad and not hidden.requires_grad)
        if hidden.is_cuda and dtype_ok and grad_ok:
            # Keep the original FP32 master: AMP casts the GEMMs; Liger uses an
            # FP32 dW accumulator and returns FP32 dW to this original parameter.
            source = labels if shift_labels is None else shift_labels
            valid = pending.resolve(source, hidden.device) if pending is not None else None
            if valid is not None:
                # Reuse the row-wise shift, including the ignored last token of each sequence.
                shift_labels = pending.targets
            loss, acc = _head_loss(head, hidden, labels, shift_labels, num_items, accuracy, token_scaling, valid)
            logits = None
        else:
            logits = head(hidden)
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=cfg.vocab_size, **loss_kwargs)
            acc = None
        aux = None
        if call["output_router_logits"]:
            aux = modeling.load_balancing_loss_func(
                outputs.router_logits, cfg.num_experts, cfg.num_experts_per_tok, attention_mask
            )
            loss = loss + cfg.router_aux_loss_coef * aux.to(loss.device)
        result = modeling.Qwen3_5MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        result.token_accuracy = acc
        return result

    owner._halo_qwen35_orig_forward = original
    patch_layer_forward(owner, forward)
    owner._halo_qwen35_flce_patched = True
    return True
