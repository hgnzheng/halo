"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
)
from halo.distributed.grad_reduce import GRAD_BUCKET_MB
from halo.distributed.numa_affinity import numa_affinity_enabled
from halo.env import env_flag, env_str, fs_probe_timeout, nccl_timeout, store_timeout, weight_sync_gather_ahead
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_OPT_FUSED_EP_CLIP": env_flag("HALO_OPT_FUSED_EP_CLIP", True),
        "HALO_OPT_FUSED_MOE_TAIL": env_flag("HALO_OPT_FUSED_MOE_TAIL", True),
        "HALO_FUSED_GLU": env_flag("HALO_FUSED_GLU", True),
        "HALO_OPT_INTRANODE_LEGACY_EP": env_flag("HALO_OPT_INTRANODE_LEGACY_EP", True),
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_OPT_HF_REPLAY_GRAPHS": env_flag("HALO_OPT_HF_REPLAY_GRAPHS", True),
        "HALO_OPT_HF_GATE_UP_SAC": env_flag("HALO_OPT_HF_GATE_UP_SAC", True),
        "HALO_OPT_HF_FINE_GC": env_flag("HALO_OPT_HF_FINE_GC", True),
        "HALO_OPT_HF_EXTENDED_GRAPHS": env_flag("HALO_OPT_HF_EXTENDED_GRAPHS", True),
        "HALO_OPT_HF_LARGE_REPLAY": env_flag("HALO_OPT_HF_LARGE_REPLAY", True),
        "HALO_OPT_HF_FP8_WEIGHT_CACHE": env_flag("HALO_OPT_HF_FP8_WEIGHT_CACHE", True),
        "HALO_OPT_HF_FP8_DX": env_flag("HALO_OPT_HF_FP8_DX"),
        "HALO_OPT_HF_AUTOGC": env_flag("HALO_OPT_HF_AUTOGC", True),
        "HALO_OPT_HF_FAST_ADAM_HOSTGAP": env_flag("HALO_OPT_HF_FAST_ADAM_HOSTGAP", True),
        "HALO_OPT_HF_EXPERT_SHADOW": env_flag("HALO_OPT_HF_EXPERT_SHADOW"),
        "HALO_OPT_HF_GDN_TILED": env_flag("HALO_OPT_HF_GDN_TILED"),
        "HALO_OPT_HF_GDN_FUSION": env_flag("HALO_OPT_HF_GDN_FUSION"),
        "HALO_OPT_HF_FP8_DISPATCH": env_flag("HALO_OPT_HF_FP8_DISPATCH"),
        "HALO_OPT_HF_QUACK_RMS": env_flag("HALO_OPT_HF_QUACK_RMS"),
        "HALO_OPT_HF_QUACK_CE": env_flag("HALO_OPT_HF_QUACK_CE"),
        "HALO_OPT_HF_WIDE_GRAPH": env_flag("HALO_OPT_HF_WIDE_GRAPH"),
        "HALO_OPT_HF_FP8_MOE": env_flag("HALO_OPT_HF_FP8_MOE", False),
        "HALO_OPT_HF_EP_BUDGET_FRACTION": env_str("HALO_OPT_HF_EP_BUDGET_FRACTION", "0.85"),
        "HALO_OPT_HF_PACK_BETA": env_flag("HALO_OPT_HF_PACK_BETA"),
        "HALO_OPT_HF_DEFER_METRICS": env_flag("HALO_OPT_HF_DEFER_METRICS"),
        "HALO_OPT_HF_SEGMENTS": env_flag("HALO_OPT_HF_SEGMENTS"),
        "HALO_OPT_HF_CONV_QKV": env_flag("HALO_OPT_HF_CONV_QKV"),
        "HALO_OPT_HF_CHUNK_NORM": env_flag("HALO_OPT_HF_CHUNK_NORM"),
        "HALO_OPT_HF_ROUTE_WEIGHTS": env_flag("HALO_OPT_HF_ROUTE_WEIGHTS"),
        "HALO_OPT_HF_PRICE_MASTER": env_flag("HALO_OPT_HF_PRICE_MASTER"),
        "HALO_OPT_HF_LAYER_STATES": env_flag("HALO_OPT_HF_LAYER_STATES"),
        "HALO_OPT_HF_COMPACT_LOSS": env_flag("HALO_OPT_HF_COMPACT_LOSS"),
        "HALO_OPT_HF_FLAT_REPLICA_GRADS": env_flag("HALO_OPT_HF_FLAT_REPLICA_GRADS"),
        "HALO_OPT_HF_SPLIT_BACKWARD": env_flag("HALO_OPT_HF_SPLIT_BACKWARD", True),
        "HALO_OPT_HF_TWO_CHUNK_EP": env_flag("HALO_OPT_HF_TWO_CHUNK_EP"),
        "HALO_OPT_QWEN35_TRUNK_GRAPHS": env_flag("HALO_OPT_QWEN35_TRUNK_GRAPHS", True),
        "HALO_OPT_ADAMW_STREAM_FP32": env_flag("HALO_OPT_ADAMW_STREAM_FP32", True),
        "HALO_OPT_GDN_FUSED_BACKWARD": env_flag("HALO_OPT_GDN_FUSED_BACKWARD", True),
        "HALO_OPT_QWEN35_ASYNC_LOSS_ROWS": env_flag("HALO_OPT_QWEN35_ASYNC_LOSS_ROWS", True),
        "HALO_OPT_GDN_GRAPH_PREP": env_flag("HALO_OPT_GDN_GRAPH_PREP", True),
        "HALO_OPT_QWEN35_ROUTER_GRAPH": env_flag("HALO_OPT_QWEN35_ROUTER_GRAPH", True),
        "HALO_OPT_GDN_FUSED_BACKWARD_2K": env_flag("HALO_OPT_GDN_FUSED_BACKWARD_2K"),
        "HALO_OPT_GDN_DIRECT_WRITE": env_flag("HALO_OPT_GDN_DIRECT_WRITE", True),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        "HALO_OPT_FSDP2_UNIT_COALESCING": env_flag("HALO_OPT_FSDP2_UNIT_COALESCING", True),
        # Tower isolation defaults on for Qwen3.5 MoE and off for other models.
        "HALO_OPT_FSDP2_ISOLATE_MEDIA_TOWERS": (
            env_flag("HALO_OPT_FSDP2_ISOLATE_MEDIA_TOWERS", False),
            env_flag("HALO_OPT_FSDP2_ISOLATE_MEDIA_TOWERS", True),
        ),
        "HALO_OPT_FSDP2_SPLIT_VOCAB": env_flag("HALO_OPT_FSDP2_SPLIT_VOCAB", True),
        "HALO_OPT_SMALL_MOE_TAIL": env_flag("HALO_OPT_SMALL_MOE_TAIL"),
        "HALO_OPT_EP_BWD_DW_OVERLAP": env_flag("HALO_OPT_EP_BWD_DW_OVERLAP", True),
        "HALO_OPT_EP_SKIP_REPLAY_GATHER": env_flag("HALO_OPT_EP_SKIP_REPLAY_GATHER", True),
        "HALO_OPT_NUMA_AUTOGRAD_WORKERS": env_flag("HALO_OPT_NUMA_AUTOGRAD_WORKERS", True),
        "HALO_OPT_NUMA_AFFINITY": numa_affinity_enabled(),
        "HALO_OPT_BF16_FP32_EXPERT_GRADS": env_flag("HALO_OPT_BF16_FP32_EXPERT_GRADS", True),
        "HALO_OPT_CACHE_PACKED_SEQ_CHECK": env_flag("HALO_OPT_CACHE_PACKED_SEQ_CHECK", True),
        "HALO_OPT_FLA_CACHE_FASTPATH": env_flag("HALO_OPT_FLA_CACHE_FASTPATH", True),
        "HALO_OPT_BUCKET_EP_REPLICATED_SYNC": env_flag("HALO_OPT_BUCKET_EP_REPLICATED_SYNC", True),
        "HALO_OPT_GDN_RECOMPUTE_HANDOFF": env_flag("HALO_OPT_GDN_RECOMPUTE_HANDOFF", True),
        "HALO_OPT_GDN_CUDA_GRAPH": env_flag("HALO_OPT_GDN_CUDA_GRAPH", True),
        "HALO_OPT_GDN_FOREACH_COPY": env_flag("HALO_OPT_GDN_FOREACH_COPY", True),
        "HALO_OPT_GDN_HANDOFF_DISPATCH": env_flag("HALO_OPT_GDN_HANDOFF_DISPATCH", True),
        "HALO_OPT_GDN_PAIRED_L2NORM": env_flag("HALO_OPT_GDN_PAIRED_L2NORM", True),
        "HALO_OPT_GDN_FUSED_GATE": env_flag("HALO_OPT_GDN_FUSED_GATE", True),
        "HALO_OPT_QWEN35_NATIVE_RMSNORM": env_flag("HALO_OPT_QWEN35_NATIVE_RMSNORM", True),
        "HALO_OPT_QWEN35_TRITON_RMSNORM": env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True),
        "HALO_OPT_REUSE_EP_BF16_WEIGHTS": env_flag("HALO_OPT_REUSE_EP_BF16_WEIGHTS", False),
        "HALO_OPT_REPLAY_MOE_SORT": env_flag("HALO_OPT_REPLAY_MOE_SORT", True),
        "HALO_OPT_REPLAY_BIASED_ROUTER": env_flag("HALO_OPT_REPLAY_BIASED_ROUTER", True),
        "HALO_OPT_BATCHED_BALANCING_BIAS": env_flag("HALO_OPT_BATCHED_BALANCING_BIAS", True),
        "HALO_OPT_FOREACH_GRAD_COPY": env_flag("HALO_OPT_FOREACH_GRAD_COPY", True),
        "HALO_OPT_REUSE_NORM_METADATA": env_flag("HALO_OPT_REUSE_NORM_METADATA", True),
        "HALO_OPT_FSDP2_PREFETCH": env_flag("HALO_OPT_FSDP2_PREFETCH", True),
        "HALO_EP_SHARED_OVERLAP": env_flag("HALO_EP_SHARED_OVERLAP"),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING which one an SDPA run of a sliding-window model loads, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
