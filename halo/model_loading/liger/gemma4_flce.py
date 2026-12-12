"""Fused linear cross-entropy forward for multimodal ``Gemma4ForConditionalGeneration``.

Routes SFT training through Liger's chunked fused linear cross-entropy with softcap and
ignored-token compaction to avoid materializing the full ``[B, S, V]`` logits tensor.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
from liger_kernel.transformers.model.loss_utils import fixed_fused_linear_cross_entropy, unpack_cross_entropy_result

from halo.env import env_flag, env_int
from halo.kernels.gemma4_compact_ce import CompactLinearCE
from halo.kernels.gemma4_perf import nvtx_range
from halo.kernels.gemma4_tiled_ce import TiledLinearCE, warm_tiled_ce
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.attention.sdpa_flex_sliding import gemma4_unpadded_masks
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.runtime.device_caps import BF16_TARGETS
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_gemma4_flce_patched"
_ORIG_FORWARD_ATTR = "_halo_gemma4_orig_forward"
_autograd_cublas_warmed: set[int] = set()


def _ensure_autograd_cublas_handle(device: torch.device) -> None:
    """Initialize the autograd worker thread's cuBLAS handle while free CUDA memory is plentiful.

    Without this, a tight-memory first step can let PyTorch's caching allocator reserve nearly all
    device memory during forward, causing the first backward GEMM's lazy ``cublasCreate(handle)``
    to fail with ``CUBLAS_STATUS_ALLOC_FAILED`` even when gigabytes remain free in the allocator cache.
    """
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _autograd_cublas_warmed:
        return
    _autograd_cublas_warmed.add(idx)
    with torch.enable_grad():
        a = torch.zeros((1, 1), device=device, dtype=torch.bfloat16, requires_grad=True)
        b = torch.zeros((1, 1), device=device, dtype=torch.bfloat16)
        (a @ b).sum().backward()


def gemma4_flce_enabled() -> bool:
    return env_flag("HALO_OPT_GEMMA4_FLCE", True)


def _gemma4_flce_compact_enabled() -> bool:
    return env_flag("HALO_OPT_GEMMA4_FLCE_COMPACT", True)


def _gemma4_flce_chunk_mem_const(
    num_tokens: int, hidden_size: int, vocab_size: int, *, total_tokens: int | None = None
) -> int:
    """Choose the largest Liger chunk constant under the target tile size for Gemma's vocabulary."""
    override = env_int("HALO_OPT_GEMMA4_FLCE_CHUNK_ROWS", 0)
    seq_tokens = num_tokens if total_tokens is None else total_tokens
    if override > 0:
        target_rows = override
    elif seq_tokens <= 4096:
        target_rows = 2048
    elif seq_tokens <= 5120 and env_flag("HALO_OPT_GEMMA4_FLCE_MID_CHUNK", True):
        target_rows = 512
    elif 5120 < seq_tokens <= 16384 and env_flag("HALO_OPT_GEMMA4_SAC", True):
        target_rows = 1024
    else:
        target_rows = 128
    if target_rows <= 0 or num_tokens <= 0 or hidden_size <= 0:
        return 1
    # Liger computes inc_factor = cdiv(V, chunk_mem_const * H), chunk_size = next_pow2(cdiv(BT, inc_factor)).
    desired_chunks = max(1, (num_tokens + target_rows - 1) // target_rows)
    # Largest integer constant with ceil(V / (C * H)) >= desired_chunks.
    if desired_chunks == 1:
        return (vocab_size + hidden_size - 1) // hidden_size
    return max(1, (vocab_size - 1) // ((desired_chunks - 1) * hidden_size))


def _can_use_gemma4_flce(
    model: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    skip_logits: bool | None,
    logits_to_keep: int | torch.Tensor,
    return_dict: bool | None,
) -> bool:
    if not gemma4_flce_enabled():
        return False
    has_labels = labels is not None or shift_labels is not None
    if not has_labels:
        return False
    want_skip = skip_logits if skip_logits is not None else model.training
    if not want_skip:
        return False
    if return_dict is False or not isinstance(logits_to_keep, int) or logits_to_keep != 0:
        return False
    if not hidden_states.is_cuda:
        return False
    head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        return False
    if head.bias is not None:
        return False
    return not hasattr(head, "base_layer")


def _supports_tiled_ce(device, supervised):
    capability = torch.cuda.get_device_capability(device)
    return capability in BF16_TARGETS if supervised else capability == (9, 0)


def _tiled_stripe(hidden, weight, token_scaling, supervised=False):
    if (
        _gemma4_flce_compact_enabled()
        and not token_scaling
        and hidden.is_cuda
        and weight.dtype == hidden.dtype == torch.bfloat16
        and weight.shape == (262144, 2816)
        and weight.is_contiguous()
        and env_flag("HALO_OPT_GEMMA4_TILED_CE", True)
        and _supports_tiled_ce(hidden.device, supervised)
    ):
        if not supervised:
            return 8192
        # Keep BF16 logit gradients below 512 MiB for normal context
        # lengths, including the optional token padding for the dW GEMM.
        width = 32768
        while width > 128 and (hidden.shape[0] + 7) * width * 2 > 512 << 20:
            width //= 2
        return width
    return 0


@nvtx_range("gemma4/lm_head_and_loss")
def _compute_gemma4_fused_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    softcap: float | None,
    valid_count: int | None = None,
    num_items_in_batch: Any = None,
    return_token_accuracy: bool = True,
    use_token_scaling: bool = False,
    head_budget: tuple[int, int] = (0, 0),
    counts=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute exact Gemma-4 softcapped causal-LM loss without materializing ``[B, S, V]`` logits."""
    if shift_labels is None:
        assert labels is not None
        padded = nn.functional.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)
        shift_labels = padded[..., 1:].contiguous()

    hidden_size = lm_head_weight.shape[-1]
    flat_hidden = hidden_states.reshape(-1, hidden_size)
    flat_targets = shift_labels.reshape(-1).to(flat_hidden.device)

    supervised = env_flag("HALO_OPT_GEMMA4_SUPERVISED_CE", True)
    if _gemma4_flce_compact_enabled():
        mask = flat_targets != LABEL_IGNORE_INDEX
        if valid_count is None:
            valid_idx = mask.nonzero(as_tuple=False).squeeze(1)
        else:
            if type(valid_count) is not int or not 0 <= valid_count <= mask.numel():
                raise ValueError("Invalid compact target count")
            torch._assert_async(mask.sum() == valid_count, "Compact target count disagrees with shifted labels")
            valid_idx = torch.nonzero_static(mask, size=valid_count).flatten()
        if valid_idx.numel() == 0:
            # Keep both hidden_states and lm_head_weight connected to the autograd graph so FSDP2
            # post-backward hooks stay balanced across ranks even on an all-ignored micro-batch.
            zero_loss = flat_hidden[:0].sum().float() + lm_head_weight[:0].sum().float()
            zero_acc = (
                torch.zeros((), device=flat_hidden.device, dtype=torch.float32) if return_token_accuracy else None
            )
            return zero_loss, zero_acc
        scored_hidden = flat_hidden.index_select(0, valid_idx)
        scored_targets = flat_targets.index_select(0, valid_idx)
    else:
        scored_hidden, scored_targets = flat_hidden, flat_targets

    stripe = _tiled_stripe(scored_hidden, lm_head_weight, use_token_scaling, supervised)
    if stripe:
        budget, limit = head_budget
        rows = scored_targets.numel()
        if supervised and lm_head_weight.requires_grad:
            rows += -rows % 8
        size = rows * lm_head_weight.shape[0] * 2
        # Reserve room for dW, the gradient stripe, statistics and reduce buffers.
        cache = size <= budget and torch.cuda.memory_allocated(scored_hidden.device) + size + limit // 10 <= limit
        chunk_rows = 0
        if supervised:
            override = env_int("HALO_OPT_GEMMA4_FLCE_CHUNK_ROWS", 0)
            chunk_rows = override if override > 0 else 1024
        elif cache and lm_head_weight.shape[0] % 32768 == 0:
            stripe = 32768
        if counts is not None:
            counts["cached_head" if cache else "recomputed_head"] += 1
            if supervised:
                counts["supervised_head"] += 1
        loss, acc = TiledLinearCE.apply(
            scored_hidden,
            lm_head_weight,
            scored_targets,
            softcap,
            num_items_in_batch is None,
            return_token_accuracy,
            stripe,
            cache,
            chunk_rows,
        )
        return loss if num_items_in_batch is None else loss / num_items_in_batch, acc

    chunk_mem_const = _gemma4_flce_chunk_mem_const(
        scored_targets.numel(), hidden_size, lm_head_weight.shape[0], total_tokens=flat_targets.numel()
    )
    if (
        valid_count is not None
        and scored_targets.numel() == valid_count
        and flat_hidden.is_cuda
        and lm_head_weight.dtype == scored_hidden.dtype == torch.bfloat16
    ):
        loss, acc = CompactLinearCE.apply(
            scored_hidden,
            lm_head_weight,
            scored_targets,
            softcap,
            chunk_mem_const,
            num_items_in_batch is None,
            return_token_accuracy,
            use_token_scaling,
        )
        return loss if num_items_in_batch is None else loss / num_items_in_batch, acc
    result = fixed_fused_linear_cross_entropy(
        scored_hidden,
        lm_head_weight,
        scored_targets,
        num_items_in_batch=num_items_in_batch,
        ignore_index=LABEL_IGNORE_INDEX,
        final_logit_softcapping=softcap,
        return_token_accuracy=return_token_accuracy,
        use_token_scaling=use_token_scaling,
        chunk_mem_const=chunk_mem_const,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def patch_gemma4_multimodal_flce() -> bool:
    """Install the fused-loss forward onto ``Gemma4ForConditionalGeneration`` (idempotent)."""
    if not gemma4_flce_enabled():
        return False

    from transformers.models.gemma4.modeling_gemma4 import (  # noqa: PLC0415
        Gemma4CausalLMOutputWithPast,
        Gemma4ForConditionalGeneration,
        slice_logits_to_keep,
    )

    if getattr(Gemma4ForConditionalGeneration, _PATCHED_ATTR, False):
        return True

    orig_forward = Gemma4ForConditionalGeneration.forward

    def gemma4_flce_forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_videos=None,
        input_features=None,
        attention_mask=None,
        input_features_mask=None,
        position_ids=None,
        image_position_ids=None,
        video_position_ids=None,
        num_frames_per_video=None,
        cache=None,
        mm_token_type_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        per_layer_inputs=None,
        mm_encoder_outputs=None,
        skip_logits: bool | None = None,
        **kwargs,
    ):
        head_budget = getattr(self, "_gemma_head_budget", (0, 0))
        valid_count = kwargs.pop("_halo_gemma4_target_count", None)
        unpadded = kwargs.pop("_halo_gemma4_unpadded", False)
        shift_labels = kwargs.get("shift_labels")
        return_dict = kwargs.get("return_dict", True)

        # Quick pre-check before deciding whether to run the fused path after the backbone.
        if not gemma4_flce_enabled() or (labels is None and shift_labels is None):
            return orig_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                input_features=input_features,
                attention_mask=attention_mask,
                input_features_mask=input_features_mask,
                position_ids=position_ids,
                image_position_ids=image_position_ids,
                video_position_ids=video_position_ids,
                num_frames_per_video=num_frames_per_video,
                cache=cache,
                mm_token_type_ids=mm_token_type_ids,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                per_layer_inputs=per_layer_inputs,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        # Pop loss-only kwargs so they do not pollute backbone forward if unsupported.
        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        return_token_accuracy = bool(kwargs.pop("return_token_accuracy", True))
        use_token_scaling = bool(kwargs.pop("use_token_scaling", False))

        if self.training and torch.is_grad_enabled() and self.lm_head.weight.is_cuda:
            device = self.lm_head.weight.device
            _ensure_autograd_cublas_handle(device)
            cfg = self.config.get_text_config()
            supervised = env_flag("HALO_OPT_GEMMA4_SUPERVISED_CE", True)
            if (
                (cfg.vocab_size, cfg.hidden_size) == (262144, 2816)
                and not use_token_scaling
                and _gemma4_flce_compact_enabled()
                and env_flag("HALO_OPT_GEMMA4_TILED_CE", True)
                and _supports_tiled_ce(device, supervised)
            ):
                warm_tiled_ce(
                    device,
                    float(getattr(cfg, "final_logit_softcapping", None) or 0),
                    return_token_accuracy,
                    cache=bool(head_budget[0]),
                    supervised=supervised,
                )

        if (
            unpadded is True
            and self.training
            and use_cache is False
            and cache is None
            and kwargs.get("past_key_values") is None
            and input_ids is not None
            and input_ids.is_cuda
            and position_ids is None
            and mm_token_type_ids is None
            and pixel_values is None
            and pixel_values_videos is None
            and input_features is None
            and mm_encoder_outputs is None
            and not torch.compiler.is_compiling()
        ):
            attention_mask = gemma4_unpadded_masks(self.config.get_text_config(), input_ids, attention_mask)

        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            input_features=input_features,
            attention_mask=attention_mask,
            input_features_mask=input_features_mask,
            position_ids=position_ids,
            cache=cache,
            mm_token_type_ids=mm_token_type_ids,
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            labels=labels,
            use_cache=use_cache,
            image_position_ids=image_position_ids,
            video_position_ids=video_position_ids,
            num_frames_per_video=num_frames_per_video,
            mm_encoder_outputs=mm_encoder_outputs,
            logits_to_keep=logits_to_keep,
            return_dict=True,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        ref_seq = (input_ids if input_ids is not None else inputs_embeds).shape[1]
        if hidden_states.shape[1] == ref_seq:
            hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)

        text_cfg = self.config.get_text_config()
        softcap = getattr(text_cfg, "final_logit_softcapping", None)

        if _can_use_gemma4_flce(self, hidden_states, labels, shift_labels, skip_logits, logits_to_keep, return_dict):
            loss, token_accuracy = _compute_gemma4_fused_loss(
                hidden_states,
                self.lm_head.weight,
                labels,
                shift_labels,
                softcap=softcap,
                valid_count=valid_count,
                head_budget=head_budget,
                counts=getattr(self, "_gemma_counts", None),
                num_items_in_batch=num_items_in_batch,
                return_token_accuracy=return_token_accuracy,
                use_token_scaling=use_token_scaling,
            )
            out = Gemma4CausalLMOutputWithPast(
                loss=loss,
                logits=None,
                cache=outputs.cache,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                image_outputs=outputs.image_outputs,
                shared_kv_states=outputs.shared_kv_states,
                router_logits=outputs.router_logits,
            )
            out.token_accuracy = token_accuracy
            return out

        logits = self.lm_head(hidden_states)
        if softcap is not None:
            logits = logits / softcap
            logits = torch.tanh(logits)
            logits = logits * softcap
        loss_kwargs = dict(kwargs)
        if shift_labels is not None:
            loss_kwargs["shift_labels"] = shift_labels
        if num_items_in_batch is not None:
            loss_kwargs["num_items_in_batch"] = num_items_in_batch
        loss = self.loss_function(logits, labels, text_cfg.vocab_size, **loss_kwargs)
        return Gemma4CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            shared_kv_states=outputs.shared_kv_states,
            router_logits=outputs.router_logits,
        )

    setattr(Gemma4ForConditionalGeneration, _ORIG_FORWARD_ATTR, orig_forward)
    setattr(Gemma4ForConditionalGeneration, _PATCHED_ATTR, True)
    patch_layer_forward(Gemma4ForConditionalGeneration, gemma4_flce_forward)
    if is_global_main_process():
        logger.info("✓ Installed Gemma4ForConditionalGeneration fused linear cross-entropy (HALO_OPT_GEMMA4_FLCE=1)")
    return True
