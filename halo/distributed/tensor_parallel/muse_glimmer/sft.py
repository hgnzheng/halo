"""Instance-local kernels and shard layout for dense Muse Glimmer training on text."""

import functools
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from types import MethodType

import torch
from torch.distributed.tensor import DTensor
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerCausalLMOutputWithPast
from trl.trainer.utils import entropy_from_logits

from halo.distributed.tensor_parallel.local_linears import runs_local_forward
from halo.distributed.tensor_parallel.muse_glimmer.decoder import install_decoder
from halo.distributed.tensor_parallel.muse_glimmer.loss import head_loss, target_rows
from halo.distributed.tensor_parallel.muse_glimmer.pointwise import Rotary, mlp_forward
from halo.distributed.tensor_parallel.muse_glimmer.projections import fp8_shape
from halo.distributed.tensor_parallel.muse_glimmer.scores import check_softcap
from halo.distributed.tensor_parallel.muse_glimmer.sequence_parallel import supports_replay_workload
from halo.distributed.tensor_parallel.muse_glimmer.vocabulary import streaming_head
from halo.env import env_flag
from halo.hardware import DeviceCapabilities
from halo.kernels.cuda_nvrtc.activation import check_activation
from halo.kernels.cuda_nvrtc.adam import requested, warm_training
from halo.kernels.cuda_nvrtc.runtime import activate
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.runtime.consensus import rank_min, reject_divergent_settings

logger = logging.getLogger(__name__)


@dataclass
class TiledMuseOutput(MuseGlimmerCausalLMOutputWithPast):
    # ModelOutput's pytree registration reconstructs only the fields present in its mapping.
    _halo_token_metrics: tuple[torch.Tensor, torch.Tensor, int | torch.Tensor] | None = None


@functools.lru_cache(maxsize=1)
def _report_tiled_loss():
    logger.info("Muse tiled softcapped cross-entropy executed")


def install_rotary(module):
    """Replace the text helper. Keep the decorated attention.forward and its cache alias intact."""
    original = module.apply_rotary_pos_emb
    if getattr(original, "_halo_bf16_rotation", False):
        return

    @functools.wraps(original)
    def rotary(q, k, cos, sin, unsqueeze_dim=1):
        if (
            unsqueeze_dim == 1
            and q.is_cuda
            and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and q.shape[-1] == k.shape[-1] == 128
            and cos.ndim == sin.ndim == 3
            and q.ndim == k.ndim == 4
            and k.shape[0] == q.shape[0]
            and k.shape[2:] == q.shape[2:]
            and cos.shape[0] in (1, q.shape[0])
            and cos.shape == sin.shape
            and cos.shape[-2:] == q.shape[-2:]
            and cos.stride(-1) == sin.stride(-1) == 1
            and not (cos.requires_grad or sin.requires_grad)
        ):
            return Rotary.apply(q, k, cos, sin)
        return original(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)

    rotary._halo_bf16_rotation = True
    module.apply_rotary_pos_emb = rotary


def bind_head(model):
    original = model.forward

    @functools.wraps(original)
    def forward(*args, **kwargs):
        if not kwargs.pop("_halo_tiled_sft", False):
            return original(*args, **kwargs)
        labels = kwargs.pop("labels")
        denominator = kwargs.pop("num_items_in_batch", None)
        index = kwargs.pop("_muse_target_rows", None)
        prepared = labels[:, 1:].reshape(-1), target_rows(labels) if index is None else index
        unpadded = kwargs.pop("_muse_unpadded", False) or kwargs.get("attention_mask") is None
        automatic = kwargs.get("position_ids") is None
        # FlashAttention gets document boundaries directly on packed decoder calls.
        # Leave explicit positions intact for rotary embeddings.
        boundaries = model._muse_decoder and all(
            kwargs.get(key) is not None for key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
        )
        if unpadded and (automatic or boundaries) and kwargs.get("cache") is None:
            kwargs["attention_mask"] = {"full_attention": None, "sliding_attention": None}
            if automatic and model._muse_decoder:
                kwargs["_muse_auto_positions"] = True
        elif unpadded:
            kwargs["attention_mask"] = None
        text = model.model.language_model
        replay = getattr(text, "_muse_replay", None)
        capture = (
            replay is not None
            and text.layers[0]._muse_capture
            and not (
                kwargs.get("output_hidden_states", text.config.output_hidden_states)
                or kwargs.get("output_attentions", text.config.output_attentions)
            )
        )
        with replay.segments() if capture else nullcontext():
            outputs = model.model(*args, **kwargs)
        model._muse_step_layout = (*outputs.last_hidden_state.shape[:2], unpadded)
        cfg = model.config.text_config
        loss, correct, entropy, count = head_loss(
            outputs.last_hidden_state,
            model.lm_head.weight,
            prepared,
            cfg.output_multiplier,
            cfg.final_logit_softcapping,
            denominator,
            entropy_from_logits,
            stream=model._muse_stream,
        )
        model._muse_supervised = count if isinstance(count, int) else 0
        _report_tiled_loss()
        return TiledMuseOutput(
            loss=loss,
            cache=outputs.cache,
            attentions=outputs.attentions,
            hidden_states=outputs.hidden_states,
            _halo_token_metrics=(correct, entropy, count),
        )

    model.forward = forward


def portable_rmsnorm(x, weight=None, *, eps, weight_offset=0.0):
    """Match Muse's weightless Q/K normalization and its centered sandwich norms."""
    z = x.float()
    variance = z.square().mean(-1, keepdim=True) + eps
    if weight is None:
        return (z * variance.pow(-0.5)).to(x.dtype)
    return (z * variance.rsqrt() * (weight.float() + weight_offset)).to(x.dtype)


def centered_norm(self, x):
    if x.is_cuda and x.dtype == torch.bfloat16 and x.stride(-1) == 1:
        from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional CUDA backend

        return rmsnorm(x, self.weight, eps=self.eps, weight_offset=1.0)
    return type(self).forward(self, x)


def install(model, args, pc):
    caps = DeviceCapabilities.probe()
    p2p, hopper = rank_min([int(caps.p2p_ok), int(caps.supports_sm90_wgmma)])
    if not hopper and (env_flag("HALO_OPT_META_FP8") or env_flag("HALO_MUSE_FP8_COLUMNS")):
        raise ValueError("Muse FP8 projections require Hopper on every rank. Disable both Muse FP8 options for BF16.")
    enabled = _install(model, args, pc, caps, p2p)
    use_cuda = enabled and not model._muse_fp8 and requested()
    reject_divergent_settings(
        {
            "Muse TP2": enabled,
            "HALO_CUDA_NVRTC": use_cuda,
            "Muse streaming loss": enabled and model._muse_stream,
            "Muse attention retention": enabled and model._muse_selective,
            "Muse decoder": enabled and model._muse_decoder,
            "Muse residency": enabled and model._muse_residency,
            "Muse decoder graph length": model._muse_graph_length if enabled else 0,
            "Muse decoder graph batch": args.per_device_train_batch_size if enabled else 0,
            "HALO_MUSE_SCORE_GRAPH": enabled and env_flag("HALO_MUSE_SCORE_GRAPH", True),
            "Muse paired columns": tuple(b.mlp._paired_columns for b in model.model.language_model.layers)
            if enabled
            else (),
            "HALO_OPT_META_FP8": enabled and env_flag("HALO_OPT_META_FP8"),
            "Muse FP8 active": enabled and model._muse_fp8,
            "HALO_MUSE_FP8_COLUMNS": enabled and env_flag("HALO_MUSE_FP8_COLUMNS"),
        },
        "Muse training path",
        "Use the same TP2 layout, device capability and projection precision on every rank.",
    )
    activate({})
    if use_cuda:
        cfg = model.config.text_config

        def verify_scores(device):
            return check_softcap(device, cfg.output_multiplier, cfg.final_logit_softcapping)

        checks = {} if model._muse_stream else {"softcap": verify_scores}
        warm_training("fused_rmsnorm_swiglu", check_activation, rank_min, **checks)
    return enabled


def _install(model, args, pc, caps=None, p2p=None):
    if not (
        type(model).__name__ == "MuseGlimmerForConditionalGeneration"
        and pc.tp_size == 2
        and (pc.data_parallel_size, pc.world_size) in ((1, 2), (4, 8))
        and pc.cp_size == 1
        and not pc.fsdp_reshard_after_forward
        and pc.ep_group_size == pc.pp_size == 1
        and not pc.lowp.enabled
        and args.bf16
        and not args.use_liger_kernel
        and args.loss_type in (None, "nll", "chunked_nll")
        and args.gradient_checkpointing
        and args.gradient_accumulation_steps == 1
        and "every_n_layers" not in (args.gradient_checkpointing_kwargs or {})
        and (args.gradient_checkpointing_kwargs or {}).get("use_reentrant") is False
    ):
        return False

    caps = caps or DeviceCapabilities.probe()
    if not caps.supports_portable_bf16:
        return False
    text = model.model.language_model
    cfg = model.config.text_config
    length = getattr(args, "max_length", None)
    batch = getattr(args, "per_device_train_batch_size", None)
    tokens = (length or 0) * (batch or 0)
    if (
        model.lm_head.bias is not None
        or cfg.hidden_activation != "silu"
        or not cfg.final_logit_softcapping
        or cfg.hidden_size != 6656
        or cfg.intermediate_size != 19968
        or cfg.vocab_size != 202048
        or cfg.head_dim != 128
        or cfg.num_attention_heads != 32
        or cfg.num_key_value_heads != 2
        or cfg.num_hidden_layers != 52
        or cfg.attention_dropout
        or cfg.attention_bias
        or cfg._attn_implementation not in ("flash_attention_2", "flash_attention_3", "flash_attention_4")
        or (cfg._attn_implementation == "flash_attention_3" and not caps.is_hopper)
    ):
        return False
    weight = model.lm_head.weight
    if not (
        isinstance(weight, DTensor)
        and weight.device_mesh.ndim == 1
        and weight.device_mesh.size() == 2
        and weight.placements[0].is_shard(0)
        and runs_local_forward(model.lm_head)
    ):
        return False
    rmsnorm = portable_rmsnorm
    if caps.supports_sm90_wgmma:
        try:
            from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional Hopper kernel
        except (ImportError, OSError):
            logger.info("Muse uses native BF16 normalization without Quack")
        else:
            for module in text.modules():
                if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
                    module.forward = MethodType(centered_norm, module)
    full_mlp = env_flag("HALO_OPT_META_FP8")
    requested = full_mlp or env_flag("HALO_MUSE_FP8_COLUMNS")
    fp8 = requested and caps.supports_sm90_wgmma and fp8_shape(tokens, cfg.hidden_size, cfg.intermediate_size // 2)
    model._muse_fp8 = fp8
    if requested:
        logger.warning(
            "Experimental DeepGEMM FP8 forward: columns=%s down=%s dX=%s. BF16 dW.",
            fp8,
            fp8 and full_mlp,
            fp8 and full_mlp,
        )
    install_rotary(modeling_muse_glimmer)
    for block in text.layers:
        module = block.mlp
        module._paired_columns = all(
            runs_local_forward(proj)
            and proj.bias is None
            and proj.weight.placements[0].is_shard(0)
            and getattr(proj, TP_OUTPUT_SHARD_SIZE_ATTR, None) == 2
            for proj in (module.gate_proj, module.up_proj)
        )
        module._fp8_columns = fp8
        module._fp8_down = fp8 and full_mlp
        if fp8 and not module._paired_columns:
            raise ValueError("FP8 requires two local bias-free column projections")
        module.forward = MethodType(mlp_forward, module)
    # Only decoder graphs capture peer collectives. Local score graphs do not need P2P.
    graph = (
        supports_replay_workload(batch, length)
        and not fp8
        and (caps.p2p_ok if p2p is None else p2p)
        and env_flag("HALO_MUSE_DECODER_GRAPH", True)
    )
    model._muse_decoder = install_decoder(text, weight.device_mesh, rmsnorm, length if graph else 0, batch)
    # Keep the loss schedule fixed when local padding changes the number of input rows.
    model._muse_stream = streaming_head(tokens)
    model._muse_selective = model._muse_stream and model._muse_decoder and pc.world_size == 8 and not fp8
    if full_mlp and fp8 and not model._muse_decoder:
        raise ValueError("The requested FP8 down projection requires a local TP2 decoder")
    model._muse_residency = (
        model._muse_decoder and pc.data_parallel_size > 1 and not fp8 and env_flag("HALO_MUSE_RESIDENCY", True)
    )
    model._muse_prefetch_two = model._muse_decoder and not model._muse_stream
    model._muse_graph_length = length if graph and model._muse_decoder else 0
    logger.info("Muse fused decoder=%s, graph length=%d", model._muse_decoder, model._muse_graph_length)
    bind_head(model)
    model._halo_muse_text_sft = True
    logger.info("Muse TP2 text kernels installed, paired MLP columns=%s", text.layers[0].mlp._paired_columns)
    return True
