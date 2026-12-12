"""Device-aware execution policy for rectangular Qwen3.5 MoE text training."""

import logging

import torch

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.env import env_flag, env_pinned, env_str
from halo.kernels.cuda_nvrtc.runtime import activate
from halo.kernels.cuda_nvrtc.startup import warm_training
from halo.kernels.fp8_expert import clear_fp8_banks
from halo.kernels.gdn_conv import matches_native_conv
from halo.kernels.qwen35_replay_graph import recurrent_state_bytes, segment_graphs, segment_pool, segment_shape
from halo.runtime.consensus import rank_min, reject_divergent_settings
from halo.runtime.device_caps import BF16_TARGETS, capability, memory_snapshot

logger = logging.getLogger(__name__)
_CONV_QKV = "HALO_OPT_HF_CONV_QKV"
_FP8_DX = "HALO_OPT_HF_FP8_DX"
_FP8_MOE = "HALO_OPT_HF_FP8_MOE"
_NVRTC = "HALO_CUDA_NVRTC"
_SEGMENTS = "HALO_OPT_HF_SEGMENTS"


def resolve_qwen35_execution(length: int, batch: int = 1, *, hopper=True, pool=None) -> dict[str, bool]:
    """Resolve explicit controls before warmup. Both replay paths own separate private memory pools."""
    if length < 1 or batch < 1:
        raise ValueError("Qwen execution requires a positive batch and sequence length")
    state_bytes = recurrent_state_bytes(batch, length)
    short = length % 64 == 0 and state_bytes <= 16 * 2**20
    extended = state_bytes <= 64 * 2**20
    fp8 = hopper and env_flag(_FP8_MOE)
    fp8_dispatch = hopper and env_flag("HALO_OPT_HF_FP8_DISPATCH")
    nvrtc = env_str(_NVRTC, "auto").strip().lower() == "auto" or env_flag(_NVRTC)
    # Amortize a second expert exchange over at least 8 MiB of BF16 inputs per half.
    large_batch = batch > 1 and length * batch * 2048 * 2 >= 16 << 20
    eligible = segment_shape(batch, length, pool)
    segments = eligible and env_flag(_SEGMENTS, True)
    return {
        _NVRTC: nvrtc and not (fp8 or fp8_dispatch),
        "HALO_OPT_HF_DEFER_METRICS": env_flag("HALO_OPT_HF_DEFER_METRICS", True),
        _SEGMENTS: segments,
        "HALO_OPT_HF_TWO_CHUNK_EP": env_flag("HALO_OPT_HF_TWO_CHUNK_EP", large_batch and not fp8),
        "HALO_OPT_HF_FLAT_REPLICA_GRADS": env_flag("HALO_OPT_HF_FLAT_REPLICA_GRADS", large_batch or segments),
        "HALO_OPT_HF_PACK_BETA": env_flag("HALO_OPT_HF_PACK_BETA", length % 64 == 0),
        "HALO_OPT_HF_CONV_QKV": env_flag("HALO_OPT_HF_CONV_QKV", eligible and length % 64 == 0),
        "HALO_OPT_HF_CHUNK_NORM": env_flag("HALO_OPT_HF_CHUNK_NORM", extended),
        "HALO_OPT_HF_ROUTE_WEIGHTS": env_flag("HALO_OPT_HF_ROUTE_WEIGHTS", True),
        "HALO_OPT_HF_PRICE_MASTER": env_flag("HALO_OPT_HF_PRICE_MASTER", True),
        "HALO_OPT_HF_LAYER_STATES": env_flag("HALO_OPT_HF_LAYER_STATES", extended or segments),
        "HALO_OPT_HF_COMPACT_LOSS": env_flag("HALO_OPT_HF_COMPACT_LOSS", True),
        "HALO_OPT_HF_GDN_FUSION": env_flag("HALO_OPT_HF_GDN_FUSION", short),
        "HALO_OPT_HF_GDN_TILED": env_flag("HALO_OPT_HF_GDN_TILED", short),
        "HALO_OPT_HF_WIDE_GRAPH": env_flag("HALO_OPT_HF_WIDE_GRAPH", short or segments),
        "HALO_OPT_HF_EXTENDED_GRAPHS": env_flag("HALO_OPT_HF_EXTENDED_GRAPHS", extended),
        "HALO_OPT_HF_LARGE_REPLAY": env_flag("HALO_OPT_HF_LARGE_REPLAY", extended),
        "HALO_OPT_HF_QUACK_CE": hopper and env_flag("HALO_OPT_HF_QUACK_CE"),
        # Preserve the upstream Liger reduction before routing, including short residuals.
        "HALO_OPT_QWEN35_TRITON_RMSNORM": env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM"),
        "HALO_OPT_HF_QUACK_RMS": hopper and env_flag("HALO_OPT_HF_QUACK_RMS"),
        _FP8_MOE: fp8,
        "HALO_OPT_HF_FP8_DISPATCH": fp8_dispatch,
        "HALO_OPT_HF_FP8_WEIGHT_CACHE": fp8 and env_flag("HALO_OPT_HF_FP8_WEIGHT_CACHE", extended),
        _FP8_DX: hopper and env_flag(_FP8_DX),
    }


def configure_qwen35_execution(stack, checkpoint, parallel, config, *, full_text):
    """COLLECTIVE before model load. Restore the process environment when the SFT invocation exits."""
    if getattr(parallel, "ep_group_size", None) != 8:
        return
    text = getattr(checkpoint, "text_config", checkpoint)
    eligible = (
        full_text
        and getattr(text, "model_type", None) in ("qwen3_5_moe_text", "qwen3_5_moe")
        and getattr(text, "hidden_size", None) == 2048
        and getattr(text, "num_experts", None) == 256
        and getattr(text, "moe_intermediate_size", None) == 512
        and getattr(text, "linear_num_value_heads", None) == 32
        and getattr(text, "linear_key_head_dim", None) == 128
        and getattr(text, "linear_value_head_dim", None) == 128
        and parallel.ep_fp32_experts
        and parallel.use_grouped_gemm
        and parallel.tp_size == parallel.cp_size == parallel.pp_size == parallel.expert_tp_size == 1
        and config.gradient_checkpointing
        and (config.gradient_checkpointing_kwargs or {}).get("use_reentrant") is True
        and config.gradient_accumulation_steps == 1
        and not config.torch_compile
        and not config.auto_find_batch_size
        and config.max_length
        and capability() in BF16_TARGETS
    )
    tokens = config.max_length * config.per_device_train_batch_size if eligible else 0
    hopper = bool(rank_min([int(capability() == (9, 0))])[0])
    flags = resolve_qwen35_execution(
        config.max_length, config.per_device_train_batch_size, hopper=hopper
    ) if tokens else {}
    # Restrict the static arena to training-only jobs with aligned row bounds.
    bound = tokens if (
        eligible and 0 < tokens * text.hidden_size * 2 <= 32 << 20 and config.max_length % 256 == 0
        and not getattr(config, "do_eval", False) and not getattr(config, "eval_on_start", False)
        and not getattr(config, "do_predict", False)
    ) else 0
    # The earlier launch check cannot distinguish an unset flag from an explicit false.
    reject_divergent_settings(
        {"tokens_per_rank": tokens, "sequence_length": config.max_length if tokens else 0, "dispatch_bound": bound, **flags},
        "Qwen3.5 execution policy", "Use matching training shapes and flags."
    )
    if not flags:
        return
    if flags[_FP8_DX] and not flags[_FP8_MOE]:
        raise ValueError("FP8 input gradients require HALO_OPT_HF_FP8_MOE=1")
    if flags[_FP8_MOE]:
        if env_flag("HALO_OPT_HF_EXPERT_SHADOW") or env_flag("HALO_OPT_REUSE_EP_BF16_WEIGHTS"):
            raise ValueError("FP8 expert banks cannot be combined with saved BF16 weight copies")
        clear_fp8_banks()
        stack.callback(clear_fp8_banks)
    if flags[_NVRTC]:
        stack.callback(activate, {})
        flags[_NVRTC] = warm_training(rank_min)
    if flags[_SEGMENTS]:
        # Agree the initial envelope before pinning flags. Each capture also
        # checks the actual free bytes after FSDP has gathered the weights.
        memory = memory_snapshot()
        budget = rank_min([segment_pool(memory)])[0]
        stack.callback(setattr, segment_graphs, "pool_limit", segment_graphs.pool_limit)
        stack.callback(setattr, segment_graphs, "trial", segment_graphs.trial)
        segment_graphs.pool_limit = budget
        if not segment_shape(config.per_device_train_batch_size, config.max_length, budget):
            # Reprice the dependent caches without replay when any rank vetoes the pool.
            fallback = resolve_qwen35_execution(
                config.max_length, config.per_device_train_batch_size, hopper=hopper, pool=budget
            )
            for key in (_SEGMENTS, "HALO_OPT_HF_WIDE_GRAPH", "HALO_OPT_HF_LAYER_STATES", "HALO_OPT_HF_FLAT_REPLICA_GRADS"):
                flags[key] = fallback[key]
        stack.callback(setattr, segment_graphs, "max_length", segment_graphs.max_length)
        segment_graphs.max_length = config.max_length
    if flags[_CONV_QKV]:
        try:
            matches = torch.cuda.is_available() and matches_native_conv(torch.device("cuda"))
        except (ImportError, RuntimeError, OSError) as exc:
            logger.warning("Fused convolution probe failed: %s", exc)
            matches = False
        if not rank_min([int(matches)])[0]:
            flags[_CONV_QKV] = False
            logger.warning(
                "BF16 convolution parity unconfirmed on %s. Keeping native convolution. "
                "The recurrent-state budget controls GDN fusion and tiling separately.",
                "another rank" if matches else "this rank",
            )
    stack.callback(setattr, capacity_scope, "fixed_tokens", capacity_scope.fixed_tokens)
    capacity_scope.fixed_tokens = bound
    for key, enabled in flags.items():
        stack.enter_context(env_pinned(key, str(int(enabled))))
    logger.info("Qwen3.5 training with %d tokens per rank, resolved flags %s", tokens, flags)
