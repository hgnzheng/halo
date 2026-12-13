"""Completion-only, chunked vocabulary projection for full GPT-OSS training."""

import functools
import logging
from dataclasses import dataclass
from types import MethodType

import torch
from transformers.models.gpt_oss.modeling_gpt_oss import MoeCausalLMOutputWithPast, load_balancing_loss_func

from halo.env import env_flag
from halo.kernels.cuda_nvrtc.experts import rmsnorm as nvrtc_rmsnorm
from halo.kernels.cuda_nvrtc.startup import warm_experts
from halo.kernels.gpt_oss_attention import warm_attention_block
from halo.kernels.gpt_oss_ce import CompletionCE
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.linear_ce import linear_ce_sum, warm_linear_ce
from halo.models.attention.gpt_oss_fast import install_gpt_oss_attention
from halo.models.families.gpt_oss_block import install_attention_block
from halo.runtime.device_caps import BF16_TARGETS, capability

logger = logging.getLogger(__name__)


@dataclass
class ChunkedOutput(MoeCausalLMOutputWithPast):
    _halo_token_metrics: tuple[torch.Tensor, torch.Tensor, int] | None = None


def collate_targets(collator, features):
    batch = collator(features)
    if "labels" in batch:
        batch["_gpt_target_rows"] = batch["labels"][:, 1:].reshape(-1).ne(-100).nonzero().flatten()
    return batch


def completion_loss(hidden, weight, labels, index, denominator, *, triton_ce=False):
    x = hidden[:, :-1].reshape(-1, hidden.size(-1)).index_select(0, index)
    targets = labels[:, 1:].reshape(-1).index_select(0, index)
    n = len(index)
    # A short batch gets a smaller workspace. The decoder graph is still live here.
    chunk = 512 if labels.numel() <= 2048 else 2048
    if torch.is_autocast_enabled("cuda"):
        weight = weight.to(torch.get_autocast_dtype("cuda"))
    if triton_ce:
        total, correct, entropy = linear_ce_sum(x, weight, targets, chunk=chunk)
    elif x.is_cuda:
        total, correct, entropy = CompletionCE.apply(x, weight, targets, chunk)
    else:
        # Portable reference for CPU and small-model equivalence tests.
        logits = torch.nn.functional.linear(x, weight)
        total = torch.nn.functional.cross_entropy(logits, targets, reduction="sum")
        with torch.no_grad():
            correct = logits.argmax(-1).eq(targets).sum()
            entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum()
    return total / (n if denominator is None else denominator), (correct, entropy, n)


def router_aux_loss(logits, experts, top_k, mask):
    """Batch the layerwise softmax and top-k. Select on probabilities, preserving BF16 ties."""
    if not isinstance(logits, tuple) or not logits or any(t.shape != logits[0].shape for t in logits):
        return load_balancing_loss_func(logits, experts, top_k, mask)
    rows = logits[0].shape[0]
    probs = torch.cat(logits).softmax(-1)
    chosen = probs.topk(top_k, dim=-1).indices
    probs = probs.view(len(logits), rows, experts).float()
    if mask is None:
        total = rows * len(logits)
        counts = sync_free_bincount(chosen, experts)
    else:
        mask = mask.reshape(rows).float()
        probs = probs * mask.view(1, rows, 1)
        total = mask.sum() * len(logits)
        weights = mask.view(1, rows, 1).expand(len(logits), rows, top_k)
        counts = sync_free_bincount(chosen, experts, weights=weights)
    return ((counts / total) * (probs.sum(dim=(0, 1)) / total)).sum() * experts


def norm_forward(self, hidden_states):
    if hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16:
        out = nvrtc_rmsnorm(hidden_states, self.weight, self.variance_epsilon)
        if out is not None:
            return out
        fallback = getattr(self, "_halo_quack_rmsnorm", None)
        if fallback is not None:
            return fallback(hidden_states, self.weight, eps=self.variance_epsilon)
    return type(self).forward(self, hidden_states)


def bind_loss(model, *, triton_ce=False):
    original = model.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        index = kwargs.pop("_gpt_target_rows", None)
        if index is None:
            return original(*args, **kwargs)
        labels = kwargs.pop("labels")
        denominator = kwargs.pop("num_items_in_batch", None)
        for key in ("skip_logits", "return_token_accuracy", "use_token_scaling"):
            kwargs.pop(key, None)
        route = kwargs.get("output_router_logits", model.config.output_router_logits)
        kwargs["output_router_logits"] = route
        mask = kwargs.get("attention_mask")
        boundaries = kwargs.get("cu_seq_lens_q")
        if (
            model.config._attn_implementation == "flash_attention_2"
            and labels.size(0) == 1
            and boundaries is not None
            and boundaries.numel() == 2
            and kwargs.get("cu_seq_lens_k") is not None
            and kwargs["cu_seq_lens_k"].numel() == 2
        ):
            # The collator emits this pair only for an unpadded document.
            kwargs["attention_mask"] = None
        outputs = model.model(*args, **kwargs)
        loss, metrics = completion_loss(
            outputs.last_hidden_state, model.lm_head.weight, labels, index, denominator, triton_ce=triton_ce
        )
        aux = None
        if route:
            aux = router_aux_loss(outputs.router_logits, model.num_experts, model.num_experts_per_tok, mask)
            loss = loss + model.router_aux_loss_coef * aux.to(loss.device)
        return ChunkedOutput(
            loss=loss,
            aux_loss=aux,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            _halo_token_metrics=metrics,
        )

    model.forward = forward
    model._halo_chunked_gpt = True


def install(model, args, pc, rank_min):
    if not (
        type(model).__name__ == "GptOssForCausalLM"
        and pc.ep_size == pc.world_size == 8
        and pc.tp_size == pc.pp_size == pc.cp_size == 1
        and pc.expert_tp_size == 1
        and not pc.fp32_non_ep_params
        and not pc.lowp.enabled
        and args.loss_type in (None, "nll", "chunked_nll")
        and args.bf16
        and model.lm_head.bias is None
        and torch.cuda.is_available()
    ):
        return
    warm_experts(torch.device("cuda"), rank_min)
    try:
        arch = capability()
    except RuntimeError:
        return
    if arch not in BF16_TARGETS or not env_flag("HALO_GPT_OSS_QUACK", True):
        return
    quack_rmsnorm = None
    if arch == (9, 0):
        from quack.rmsnorm import rmsnorm as quack_rmsnorm  # noqa: PLC0415 - optional CUDA backend

        if not callable(quack_rmsnorm):
            raise RuntimeError("Missing GPT-OSS Quack kernels")
    for module in model.model.modules():
        if type(module).__name__ == "GptOssRMSNorm":
            module._halo_quack_rmsnorm = quack_rmsnorm
            module.forward = MethodType(norm_forward, module)
    install_gpt_oss_attention(model)
    triton_ce = env_flag("HALO_GPT_OSS_TRITON_CE", True)
    block = env_flag("HALO_GPT_OSS_TRITON_ATTENTION", True)
    config = model.config
    if triton_ce:
        warm_linear_ce(config.vocab_size, config.hidden_size)
    block = block and (config.head_dim, config.num_attention_heads, config.num_key_value_heads) == (64, 64, 8)
    if block:
        warm_attention_block(torch.device("cuda"), config.hidden_size, 64, 8, config.rms_norm_eps)
        install_attention_block(model)
    bind_loss(model, triton_ce=triton_ce)
    logger.info(f"GPT-OSS chunked completion loss, Triton CE={triton_ce}, fused attention block={block}")
