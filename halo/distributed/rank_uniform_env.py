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
from halo.env import (
    cuda_nvrtc_enabled,
    env_flag,
    env_int,
    env_str,
    fs_probe_timeout,
    nccl_timeout,
    store_timeout,
    weight_sync_gather_ahead,
)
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
        "HALO_CUDA_NVRTC": cuda_nvrtc_enabled(),
        "HALO_OPT_GEMMA4_FLASH512": env_flag("HALO_OPT_GEMMA4_FLASH512", True),
        "HALO_OPT_GEMMA_FLASH512_ENABLE": env_flag("HALO_OPT_GEMMA_FLASH512_ENABLE", False),
        "HALO_OPT_GEMMA4_RETAIN_FP32_PROBS": env_flag("HALO_OPT_GEMMA4_RETAIN_FP32_PROBS", True),
        "HALO_OPT_GEMMA4_SUPERVISED_CE": env_flag("HALO_OPT_GEMMA4_SUPERVISED_CE", True),
        "HALO_OPT_GEMMA4_ATTENTION_MODE": env_int("HALO_OPT_GEMMA4_ATTENTION_MODE", 2),
        "HALO_OPT_GEMMA4_RESIDUAL": env_flag("HALO_OPT_GEMMA4_RESIDUAL", True),
        "HALO_OPT_GEMMA4_TILED_CE": env_flag("HALO_OPT_GEMMA4_TILED_CE", True),
        "HALO_OPT_GEMMA4_LONG_REPLAY": env_flag("HALO_OPT_GEMMA4_LONG_REPLAY", True),
        "HALO_OPT_GEMMA4_RETENTION": env_flag("HALO_OPT_GEMMA4_RETENTION", True),
        "HALO_OPT_GEMMA4_RETAIN_MIB": env_int("HALO_OPT_GEMMA4_RETAIN_MIB", None),
        "HALO_OPT_GEMMA4_LL_CAPACITY": env_int("HALO_OPT_GEMMA4_LL_CAPACITY", 4096),
        "gemma_ll_qp_depth": os.getenv("NVSHMEM_QP_DEPTH", "1024") if env_flag("HALO_OPT_GEMMA4_LL_FP8") else None,
        "HALO_OPT_GEMMA4_LL_FP8": env_flag("HALO_OPT_GEMMA4_LL_FP8"),
        "HALO_OPT_GEMMA4_STATIC_EP": env_flag("HALO_OPT_GEMMA4_STATIC_EP"),
        "HALO_OPT_GEMMA4_QUACK_NORM": env_flag("HALO_OPT_GEMMA4_QUACK_NORM"),
        "HALO_OPT_GEMMA4_EXPERT_FP8": env_flag("HALO_OPT_GEMMA4_EXPERT_FP8", env_flag("HALO_GEMMA4_FP8")),
        "HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND": env_str("HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND", "deepgemm"),
        "HALO_OPT_GEMMA4_FP8_WGRAD": env_flag("HALO_OPT_GEMMA4_FP8_WGRAD"),
        "HALO_OPT_GEMMA4_RAGGED_DW": env_flag("HALO_OPT_GEMMA4_RAGGED_DW", True),
        "HALO_OPT_GEMMA4_COMPACT_CE": env_flag("HALO_OPT_GEMMA4_COMPACT_CE", True),
        "HALO_OPT_GEMMA4_DENSE_FP8": env_flag("HALO_OPT_GEMMA4_DENSE_FP8", env_flag("HALO_GEMMA4_FP8")),
        "HALO_OPT_GEMMA4_DENSE_FP8_GRAD": env_flag("HALO_OPT_GEMMA4_DENSE_FP8_GRAD", False),
        "HALO_OPT_GEMMA4_BRANCH_OVERLAP": env_flag("HALO_OPT_GEMMA4_BRANCH_OVERLAP", True),
        "HALO_OPT_GEMMA4_EARLY_DW": env_flag("HALO_OPT_GEMMA4_EARLY_DW", True),
        "HALO_OPT_GEMMA4_CACHE_HEAD": env_flag("HALO_OPT_GEMMA4_CACHE_HEAD", True),
        "HALO_OPT_GEMMA4_GRAPH": env_flag("HALO_OPT_GEMMA4_GRAPH", True),
        "HALO_OPT_GEMMA4_SAC": env_flag("HALO_OPT_GEMMA4_SAC", True),
        "HALO_OPT_EP_BWD_DW_OVERLAP": env_flag("HALO_OPT_EP_BWD_DW_OVERLAP", True),
        "HALO_OPT_FSDP2_PREFETCH": env_flag("HALO_OPT_FSDP2_PREFETCH", True),
        "HALO_OPT_FSDP2_UNIT_COALESCING": env_flag("HALO_OPT_FSDP2_UNIT_COALESCING", True),
        "HALO_OPT_FSDP2_ISOLATE_MEDIA_TOWERS": env_flag("HALO_OPT_FSDP2_ISOLATE_MEDIA_TOWERS", False),
        "HALO_OPT_GEMMA4_FSDP_UNIT_LAYERS": env_int("HALO_OPT_GEMMA4_FSDP_UNIT_LAYERS", 0),
        "HALO_OPT_GEMMA4_STATIC_TEXT_ONLY": env_flag("HALO_OPT_GEMMA4_STATIC_TEXT_ONLY", False),
        "HALO_OPT_GEMMA_HOST_PRESENCE": env_flag("HALO_OPT_GEMMA_HOST_PRESENCE", True),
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
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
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
