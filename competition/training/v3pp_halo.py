"""Entry for the pinned offline collator, plus CPU validation in the Halo image."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

ONLINE = dict(
    loss_type="dapo",
    epsilon=0.20,
    epsilon_high=0.28,
    scale_rewards="none",
    mask_truncated_completions=True,
    drop_degenerate_groups=True,
)
ENV_ONLY = dict(
    isr_geo_band_min=0.95,
    isr_geo_band_max=1.05,
    isr_opsm_delta=0.04,
    isr_veto_min=1.0e-4,
    skip_update_masked_frac=0.4,
    train_on_sampled_tokens=True,
    vllm_importance_sampling_correction=True,
    vllm_importance_sampling_mode="token_truncate",
    vllm_importance_sampling_clip_max=3.0,
)


def no_std(rewards_list, method, best_completion_emphasis):
    # For exactly [1,0], Halo minmax gives [+1,-1]. Half is the mean-centered
    # advantage, with no reward std divisor. Preserve Halo's native winner boost.
    from halo.trainers.grpo.objective.advantages import compute_group_advantages

    if list(rewards_list) != [1.0, 0.0] or method != "minmax":
        raise ValueError("Expected one ordered binary contrast")
    return [
        a / 2
        for a in compute_group_advantages(
            rewards_list, method, best_completion_emphasis
        )
    ]


def validate_adapter(folder):
    """Default PEFT initializes every attention LoRA B matrix to zero."""
    import torch
    from safetensors import safe_open

    changed = False
    with safe_open(
        Path(folder) / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as f:
        keys = set(f.keys())
        expected = {
            f"base_model.model.model.layers.{i}.self_attn.{proj}_proj.lora_{kind}.weight"
            for i in range(24)
            for proj in "qkvo"
            for kind in "AB"
        }
        if keys != expected:
            raise ValueError("Incomplete or unexpected attention adapter")
        for key in keys:
            tensor = f.get_tensor(key)
            if not torch.isfinite(tensor).all():
                raise ValueError("Non-finite adapter weights")
            if ".lora_B." in key and tensor.count_nonzero().item():
                changed = True
    if not changed:
        raise ValueError("All LoRA B matrices are zero")


def train_pairs():
    if os.environ.get("V3PP_GPU_JOB") != "execute" or not os.environ.get(
        "CUDA_VISIBLE_DEVICES"
    ):
        raise RuntimeError("Use the runner with an authorized allocation")
    import halo.trainers.grpo.offline.group_rows as rows
    import offline_masked

    with patch.object(rows, "compute_group_advantages", no_std):
        offline_masked.main()


def parse_stage(config, world, sft):
    import halo.distributed.parallelism_config as topology
    from halo.configs.parallelism_arguments import parallelism_config_from_args
    from halo.configs.parser import HaloArgumentParser
    from scripts.training import sft as supervised
    from scripts.training.grpo import offline

    if sft:
        script, config_cls, trainer = (
            supervised.SFTScriptArguments,
            supervised.SFTConfig,
            supervised.DistributedSFTTrainer,
        )
    else:
        script, config_cls, trainer = (
            offline.OfflineGRPOScriptArguments,
            offline.OfflineGRPOConfig,
            offline.OfflineGRPOTrainer,
        )
    parser = HaloArgumentParser(
        (script, config_cls, offline.ModelArguments, offline.ParallelismArguments)
    )
    args, cfg, model, dist = parser.parse_dict(
        parser.load_values([str(config), "--use_cpu=true"])
    )
    if sft:
        supervised.reject_unsupported_sft_data_options(cfg, dist)
    # No distributed group in a CPU-only container. Supply just the dimensions.
    with (
        patch.object(topology, "get_global_world_size", return_value=world),
        patch.object(topology, "get_local_world_size", return_value=world),
    ):
        mesh = parallelism_config_from_args(
            dist, trainer_cls=trainer, training_config=cfg
        )
    if (
        mesh.ep_size != world
        or mesh.data_parallel_size
        * cfg.gradient_accumulation_steps
        * cfg.per_device_train_batch_size
        != 32
    ):
        raise ValueError("unexpected parallelism")
    return args, cfg, model, dist


def probe_online():
    """Check which flags the other trainers accept. Neither consumes stored pairs."""
    from halo.configs.parser import HaloArgumentParser
    from halo.trainers.grpo.environmental.environmental_rules import (
        reject_inert_isr_stages,
    )
    from scripts.training.grpo import environmental as e
    from scripts.training.grpo import online as o

    common = dict(
        use_cpu=True,
        model_name_or_path=os.environ.get("TRAINING_BASE_DIR", "/base"),
        dataset=["/panel.jsonl"],
        report_to=[],
        num_generations=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        output_dir=str(Path(os.environ.get("TRAINING_SCRATCH_DIR", "/scratch")) / "probe"),
        **ONLINE,
    )
    ordinary = HaloArgumentParser(
        (
            o.OnlineGRPOScriptArguments,
            o.GRPOConfig,
            o.ModelArguments,
            o.ParallelismArguments,
        )
    )
    _, g, _, _ = ordinary.parse_dict(dict(common))
    env = HaloArgumentParser(
        (
            e.EnvironmentalGRPOScriptArguments,
            e.EnvironmentConfig,
            e.AsyncRolloutConfig,
            e.GRPOConfig,
            e.ModelArguments,
            e.ParallelismArguments,
        )
    )
    _, _, a, c, _, _ = env.parse_dict(dict(common, **ENV_ONLY))
    reject_inert_isr_stages(
        a.build_isr_mask_config(),
        a.train_on_sampled_tokens and c.vllm_importance_sampling_correction,
        a.skip_update_masked_frac,
    )
    if g.epsilon_high != 0.28 or c.epsilon_high != 0.28:
        raise ValueError("Clip-Higher parsing failed")


def validate(root, world, names):
    import torch

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or list(
        Path("/dev").glob("nvidia*")
    ):
        raise RuntimeError("CPU validation needs hidden devices")
    for name in names:
        parse_stage(root / name / "train.yaml", world, name == "sft")
    probe_online()
    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected CUDA initialization")


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
    else:
        train_pairs()
