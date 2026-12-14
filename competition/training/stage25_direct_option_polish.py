#!/usr/bin/env python3
"""Standalone Stage 2.5 Direct Option-Logit Proper-Scoring Trainer.

Supports continuation from a merged checkpoint or base snapshot using a fresh LoRA:
  - Direct clinical rows (``row_type == "direct"``):
      Extracts the ``k`` legal option-letter logits at the final prompt position (``logits_to_keep=1``),
      computes ``q = softmax(z.float())``, and minimizes the strictly proper scoring loss:
          L = -log q_y + brier_weight * B_k(q, y)
      where B_2(q, y) = (q_0 - 1{y=0})^2 and B_3(q, y) = sum_j (q_j - 1{y=j})^2.
  - Retention and explanation LM rows (``row_type == "lm"``):
      Computes per-row mean shifted assistant-only LM cross-entropy in FP32 (using ``logits_to_keep``),
      normalized by global batch weight mass so 1-rank and 8-rank updates match to numerical tolerance.

Every microstep is rank-synchronized across all 8 ranks via ``SequentialSampler`` and
runtime ``all_gather_object`` checks. All directory paths are configurable via CLI flags
or environment variables (``TRAINING_MODEL_DIR``, ``TRAINING_DATA_DIR``, ``TRAINING_OUT_DIR``,
``TRAINING_SCRATCH_DIR``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

LABEL_IGNORE_INDEX = -100
HERE = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(os.environ.get("TRAINING_DATA_DIR", str(HERE / "data")))
DEFAULT_MODEL_DIR = Path(os.environ.get("TRAINING_MODEL_DIR", "/model"))
DEFAULT_OUT_DIR = Path(os.environ.get("TRAINING_OUT_DIR", "/out"))

NEMOTRON_LORA_SCOPES: dict[str, dict[str, Any]] = {
    "standard": {
        "lora_target_modules": r"(?:model|backbone)\.layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj)",
        "target_weight_regex": r"^backbone\.layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj)\.weight$",
        "expected_target_modules": 70,
    },
    "attn-only": {
        "lora_target_modules": r"(?:model|backbone)\.layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj)",
        "target_weight_regex": r"^backbone\.layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
        "expected_target_modules": 24,
    },
}

TRACK_TRAIN_SPECS: dict[str, dict[str, Any]] = {
    "ft-meta": {
        "default_dataset_name": "stage25_ft_meta.tokenized.jsonl",
        "expected_rows": 6144,
        "global_batch_size": 64,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_steps": 96,
        "learning_rate": 5e-6,
        "lr_scheduler_type": "linear",
        "warmup_steps": 4,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "lora_target_modules": (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
        ),
        "target_weight_regex": (
            r".*language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
        ),
        "expected_target_modules": 364,
        "expected_router_tensors": 0,
        "expert_parallel_size": 1,
        "fsdp_reshard_after_forward": True,
        "use_reentrant": False,
        "use_grouped_gemm": False,
        "attn_implementation": None,
        "max_length": 8192,
    },
    "ft-gpt-oss": {
        "default_dataset_name": "stage25_ft_gpt_oss.tokenized.jsonl",
        "expected_rows": 2560,
        "global_batch_size": 32,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "max_steps": 80,
        "learning_rate": 5e-6,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 3,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.0,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "target_weight_regex": r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$",
        "expected_target_modules": 96,
        "expected_router_tensors": 48,
        "expert_parallel_size": 8,
        "fsdp_reshard_after_forward": False,
        "use_reentrant": True,
        "use_grouped_gemm": True,
        "attn_implementation": "flex_attention",
        "max_length": 8192,
    },
    "ft-nemotron": {
        "default_dataset_name": "stage25_ft_nemotron.tokenized.jsonl",
        "expected_rows": 6144,
        "global_batch_size": 64,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "max_steps": 96,
        "learning_rate": 5e-6,
        "lr_scheduler_type": "linear",
        "warmup_steps": 4,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "lora_target_modules": NEMOTRON_LORA_SCOPES["standard"]["lora_target_modules"],
        "target_weight_regex": NEMOTRON_LORA_SCOPES["standard"]["target_weight_regex"],
        "expected_target_modules": NEMOTRON_LORA_SCOPES["standard"]["expected_target_modules"],
        "expected_router_tensors": 48,
        "expected_router_params_live": 23,
        "expert_parallel_size": 8,
        "fsdp_reshard_after_forward": False,
        "use_reentrant": True,
        "use_grouped_gemm": False,
        "attn_implementation": None,
        "pad_token": "<unk>",
        "max_length": 8192,
    },
}


def resolve_lora_scope(track: str, lora_scope: str = "standard") -> dict[str, Any]:
    spec = TRACK_TRAIN_SPECS[track]
    if track == "ft-nemotron":
        if lora_scope not in NEMOTRON_LORA_SCOPES:
            raise ValueError(
                f"Unsupported lora_scope {lora_scope!r} for ft-nemotron; expected one of {sorted(NEMOTRON_LORA_SCOPES)}"
            )
        return dict(NEMOTRON_LORA_SCOPES[lora_scope])
    if lora_scope != "standard":
        raise ValueError(f"--lora-scope={lora_scope!r} is only supported for ft-nemotron")
    return {
        "lora_target_modules": spec["lora_target_modules"],
        "target_weight_regex": spec["target_weight_regex"],
        "expected_target_modules": spec["expected_target_modules"],
    }


def compute_direct_option_loss(
    last_logits: "torch.Tensor",
    option_token_ids: Sequence[int],
    y_presented: int,
    *,
    brier_weight: float = 0.25,
) -> tuple["torch.Tensor", dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    opt_ids = [int(x) for x in option_token_ids]
    k = len(opt_ids)
    if k not in (2, 3):
        raise ValueError(f"Expected 2 or 3 legal option token IDs, got {k}: {opt_ids}")
    if len(set(opt_ids)) != k:
        raise ValueError(f"Duplicate option token IDs are prohibited: {opt_ids}")
    if not (0 <= int(y_presented) < k):
        raise ValueError(f"y_presented={y_presented} out of range for k={k}")
    if last_logits.ndim == 1:
        last_logits = last_logits.unsqueeze(0)
    if last_logits.ndim != 2:
        raise ValueError(f"Expected last_logits shape [B, V], got {tuple(last_logits.shape)}")
    vocab = int(last_logits.size(-1))
    if any(tok < 0 or tok >= vocab for tok in opt_ids):
        raise ValueError(f"Option token ID out of vocab bounds [0, {vocab}): {opt_ids}")

    idx_t = torch.tensor(opt_ids, device=last_logits.device, dtype=torch.long)
    opt_logits = last_logits[:, idx_t].float()
    log_q = F.log_softmax(opt_logits, dim=-1)
    q = log_q.exp()

    y_idx = int(y_presented)
    nll = -log_q[:, y_idx].mean()

    if k == 2:
        target_a = 1.0 if y_idx == 0 else 0.0
        brier = (q[:, 0] - target_a).square().mean()
    else:
        one_hot = torch.zeros(k, device=opt_logits.device, dtype=torch.float32)
        one_hot[y_idx] = 1.0
        brier = (q - one_hot.unsqueeze(0)).square().sum(dim=-1).mean()

    loss = nll + float(brier_weight) * brier
    q_det = q.detach()[0].cpu().tolist()
    return loss, {
        "nll": float(nll.detach().item()),
        "brier": float(brier.detach().item()),
        "p_true": float(q_det[y_idx]),
        "probs": [float(v) for v in q_det],
    }


def compute_lm_assistant_loss(logits: "torch.Tensor", labels: "torch.Tensor") -> "torch.Tensor":
    import torch
    import torch.nn.functional as F

    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError(
            f"Expected logits [B, T, V] and labels [B, T], got {tuple(logits.shape)} and {tuple(labels.shape)}"
        )
    if logits.size(0) != labels.size(0) or logits.size(1) != labels.size(1):
        raise ValueError(f"Shape mismatch: logits {tuple(logits.shape)} vs labels {tuple(labels.shape)}")

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != LABEL_IGNORE_INDEX
    if not mask.any():
        raise ValueError("LM row has zero supervised (non-ignored) assistant tokens")

    if logits.size(0) == 1:
        active_logits = shift_logits[mask].float()
        active_labels = shift_labels[mask]
        return F.cross_entropy(active_logits, active_labels, reduction="mean")

    per_row = []
    for b in range(logits.size(0)):
        mb = mask[b]
        if not mb.any():
            raise ValueError(f"LM batch row {b} has zero supervised tokens")
        per_row.append(F.cross_entropy(shift_logits[b, mb].float(), shift_labels[b, mb], reduction="mean"))
    return torch.stack(per_row).mean()


def normalize_global_batch_weights(raw_weights: Sequence[float]) -> list[float]:
    ws = [float(w) for w in raw_weights]
    if not ws or any(not math.isfinite(w) or w <= 0.0 for w in ws):
        raise ValueError(f"Invalid raw weights: {ws}")
    tot = sum(ws)
    g = float(len(ws))
    return [w * g / tot for w in ws]


def _tensor_sha256(t: "torch.Tensor") -> str:
    import torch

    return hashlib.sha256(t.detach().contiguous().cpu().view(t.dtype).view(torch.uint8).numpy().tobytes()).hexdigest()


def _normalize_adapter_key(name: str, *, track: str | None = None) -> tuple[str, str] | None:
    m = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight", name)
    if not m:
        return None
    key = m.group(1).replace(".original_attention.", ".") + ".weight"
    if track == "ft-nemotron" and key.startswith("model.layers."):
        key = "backbone." + key[len("model."):]
    return key, m.group(2)


def merge_lora_adapter_cpu(
    *,
    track: str,
    base_model_dir: Path,
    adapter_dir: Path,
    merged_out_dir: Path,
    lora_scope: str = "standard",
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    spec = TRACK_TRAIN_SPECS[track]
    scope_cfg = resolve_lora_scope(track, lora_scope)
    if not base_model_dir.is_dir():
        raise FileNotFoundError(f"Base model dir not found: {base_model_dir}")
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter dir not found: {adapter_dir}")

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if r != spec["lora_r"] or int(alpha) != spec["lora_alpha"]:
        raise ValueError(f"Adapter rank/alpha mismatch: ({r}, {alpha}) vs expected ({spec['lora_r']}, {spec['lora_alpha']})")
    if cfg.get("bias", "none") != "none":
        raise ValueError(f"Unsupported adapter bias: {cfg.get('bias')}")
    for bad_k in ("use_dora", "use_rslora", "modules_to_save", "rank_pattern", "alpha_pattern", "fan_in_fan_out"):
        if cfg.get(bad_k):
            raise ValueError(f"Unsupported adapter option {bad_k}={cfg.get(bad_k)}")

    adapter_state = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    target_re = re.compile(scope_cfg["target_weight_regex"])
    factors: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in adapter_state.items():
        if any(tok in k for tok in (".router.", ".gate.", ".experts.", "embed_tokens", "embeddings", "lm_head")):
            raise ValueError(f"Prohibited tensor in LoRA adapter: {k}")
        parsed = _normalize_adapter_key(k, track=track)
        if parsed is None:
            raise ValueError(f"Unexpected adapter key: {k}")
        base_key, ab = parsed
        if not target_re.match(base_key):
            raise ValueError(f"Adapter target outside track allowlist ({track}, scope={lora_scope}): {base_key}")
        pair = factors.setdefault(base_key, {})
        if ab in pair:
            raise ValueError(f"Duplicate LoRA factor {ab} for {base_key}")
        pair[ab] = v

    if len(factors) != scope_cfg["expected_target_modules"] or not all(set(v) == {"A", "B"} for v in factors.values()):
        raise ValueError(
            f"Adapter module count mismatch for {track} (scope={lora_scope}): "
            f"got {len(factors)}, expected {scope_cfg['expected_target_modules']}"
        )

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "processor_config.json",
    ):
        src_p = base_model_dir / name
        if src_p.is_file():
            shutil.copyfile(src_p.resolve(strict=True), merged_out_dir / name)

    index_path = base_model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        wmap = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_names = sorted(set(wmap.values()))
    else:
        shard_names = sorted(p.name for p in base_model_dir.glob("*.safetensors") if p.is_file())
    if not shard_names:
        raise FileNotFoundError(f"No safetensors shards found in {base_model_dir}")

    matched_targets: set[str] = set()
    changed_targets = 0
    unchanged_non_targets = 0
    router_tensors_verified = 0
    nan_count = 0
    shard_digests: dict[str, str] = {}
    scale = alpha / float(r)

    for sname in shard_names:
        src_shard = (base_model_dir / sname).resolve(strict=True)
        dst_shard = merged_out_dir / sname
        out_tensors: dict[str, torch.Tensor] = {}
        before_non_target_hashes: dict[str, str] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f:
            metadata = f.metadata() or {}
            for key in f.keys():
                t = f.get_tensor(key)
                if key in factors:
                    matched_targets.add(key)
                    a = factors[key]["A"]
                    b = factors[key]["B"]
                    if a.shape != (r, t.shape[1]) or b.shape != (t.shape[0], r):
                        raise ValueError(
                            f"Shape mismatch on {key}: base={tuple(t.shape)} A={tuple(a.shape)} B={tuple(b.shape)}"
                        )
                    merged = torch.addmm(t.float(), b.float(), a.float(), alpha=scale).to(t.dtype)
                    if not torch.isfinite(merged).all().item():
                        nan_count += 1
                        raise RuntimeError(f"Non-finite values after LoRA merge on {key}")
                    if not torch.equal(t, merged):
                        changed_targets += 1
                    out_tensors[key] = merged.contiguous()
                else:
                    if not torch.isfinite(t).all().item():
                        nan_count += 1
                        raise RuntimeError(f"Non-finite value in base non-target tensor {key}")
                    before_non_target_hashes[key] = _tensor_sha256(t)
                    out_tensors[key] = t
                    unchanged_non_targets += 1
                    if ".router." in key or ".gate." in key:
                        router_tensors_verified += 1
        save_file(out_tensors, str(dst_shard), metadata=metadata)
        with safe_open(str(dst_shard), framework="pt", device="cpu") as vf:
            for key, expected_hash in before_non_target_hashes.items():
                if _tensor_sha256(vf.get_tensor(key)) != expected_hash:
                    raise RuntimeError(f"Non-target tensor drift detected after save on {key}")
            for key in matched_targets:
                if key in vf.keys() and not torch.isfinite(vf.get_tensor(key)).all().item():
                    raise RuntimeError(f"Read-back non-finite tensor on {key}")
        h = hashlib.sha256()
        with dst_shard.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        shard_digests[sname] = h.hexdigest()

    if matched_targets != set(factors.keys()):
        missing = sorted(set(factors.keys()) - matched_targets)
        raise RuntimeError(f"Adapter targets missing from base checkpoint: {missing[:5]}")
    if spec["expected_router_tensors"] and router_tensors_verified != spec["expected_router_tensors"]:
        raise RuntimeError(
            f"Router tensor count mismatch: verified {router_tensors_verified}, expected {spec['expected_router_tensors']}"
        )

    receipt = {
        "track": track,
        "lora_scope": lora_scope,
        "lora_r": r,
        "lora_alpha": alpha,
        "targets_total": len(matched_targets),
        "targets_changed": changed_targets,
        "unchanged_non_targets_verified": unchanged_non_targets,
        "router_tensors_verified": router_tensors_verified,
        "nan_count": nan_count,
        "shard_sha256": shard_digests,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (merged_out_dir.parent / "merge_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def build_train_yaml_dict(
    track: str,
    *,
    model_path: str | None = None,
    output_dir: str | None = None,
    dataset_path: str | None = None,
    lora_scope: str = "standard",
    learning_rate: float | None = None,
    warmup_steps: int | None = None,
    max_steps: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    spec = TRACK_TRAIN_SPECS[track]
    scope_cfg = resolve_lora_scope(track, lora_scope)
    steps = int(max_steps if max_steps is not None else spec["max_steps"])
    cfg: dict[str, Any] = {
        "model_name_or_path": str(model_path or DEFAULT_MODEL_DIR),
        "output_dir": str(output_dir or (DEFAULT_OUT_DIR / "checkpoints")),
        "dataset": [str(dataset_path or (DEFAULT_DATA_DIR / spec["default_dataset_name"]))],
        "bf16": True,
        "fp16": False,
        "use_peft": True,
        "lora_r": int(spec["lora_r"]),
        "lora_alpha": int(spec["lora_alpha"]),
        "lora_dropout": float(spec["lora_dropout"]),
        "lora_target_modules": scope_cfg["lora_target_modules"],
        "per_device_train_batch_size": int(spec["per_device_train_batch_size"]),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(spec["gradient_accumulation_steps"]),
        "max_steps": steps,
        "num_train_epochs": 1.0,
        "learning_rate": float(learning_rate if learning_rate is not None else spec["learning_rate"]),
        "lr_scheduler_type": str(spec["lr_scheduler_type"]),
        "warmup_steps": int(warmup_steps if warmup_steps is not None else spec["warmup_steps"]),
        "weight_decay": float(spec["weight_decay"]),
        "max_grad_norm": float(spec["max_grad_norm"]),
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1.0e-8,
        "optim": "adamw_torch",
        "max_length": int(spec["max_length"]),
        "packing": False,
        "remove_unused_columns": False,
        "eval_strategy": "no",
        "test_size": None,
        "logging_steps": 1,
        "logging_first_step": True,
        "save_strategy": "steps",
        "save_steps": steps,
        "save_total_limit": 1,
        "save_only_model": True,
        "report_to": [],
        "resume_from_checkpoint": False,
        "seed": int(seed),
        "data_seed": int(seed),
        "dataloader_drop_last": False,
        "dataloader_num_workers": 0,
        "expert_parallel_size": int(spec["expert_parallel_size"]),
        "moe_balancing": "none",
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": bool(spec["use_reentrant"])},
        "fsdp_reshard_after_forward": bool(spec["fsdp_reshard_after_forward"]),
        "use_liger_kernel": False,
        "assistant_only_loss": False,
        "loss_type": "nll",
    }
    if spec["use_grouped_gemm"]:
        cfg["use_grouped_gemm"] = True
    if spec["attn_implementation"]:
        cfg["attn_implementation"] = spec["attn_implementation"]
    if track == "ft-gpt-oss":
        cfg["train_sinks"] = False
        cfg["reset_sinks"] = False
        cfg["merge_expert_lora_on_save"] = False
        cfg["frozen_quantized_experts"] = False
        cfg["save_sharded_ep"] = False
        cfg["model_init_kwargs"] = {"output_router_logits": False, "router_aux_loss_coef": 0.0}
    elif track == "ft-nemotron":
        cfg["pad_token"] = str(spec["pad_token"])
        cfg["save_sharded_ep"] = False
        cfg["trust_remote_code"] = False
        cfg["dataset_num_proc"] = 1
        cfg["generate_eval_examples"] = False
        cfg["log_decoded_samples"] = False
    return cfg


def run_halo_worker_train(
    *,
    track: str,
    train_yaml: Path,
    dataset_path: Path,
    out_dir: Path,
    brier_weight: float,
    lora_scope: str = "standard",
) -> None:
    if os.environ.get("STAGE25_EXECUTE") != "1" or os.environ.get("WORLD_SIZE") != "8":
        raise RuntimeError("Worker training requires 8-rank torchrun (STAGE25_EXECUTE=1, WORLD_SIZE=8)")

    import torch
    import torch.distributed as dist
    from datasets import Dataset
    from torch.utils.data import SequentialSampler

    from scripts.training import sft
    from halo.runtime.collectives import barrier
    from halo.runtime.ranks import is_global_main_process
    from halo.trainers.sft import DistributedSFTTrainer

    spec = TRACK_TRAIN_SPECS[track]
    rows = [json.loads(line) for line in dataset_path.open(encoding="utf-8") if line.strip()]
    if len(rows) % 8 != 0:
        raise ValueError(f"Dataset row count {len(rows)} must divide by 8")

    def _collate_stage25(items: list[dict[str, Any]]) -> dict[str, Any]:
        (item,) = items
        ids = torch.tensor([item["input_ids"]], dtype=torch.long)
        mask = torch.ones_like(ids)
        row_type = str(item["row_type"])
        batch: dict[str, Any] = {
            "row_type": row_type,
            "input_ids": ids,
            "attention_mask": mask,
            "loss_weight": float(item["loss_weight"]),
            "raw_weight": float(item["raw_weight"]),
        }
        if row_type == "direct":
            batch["option_token_ids"] = [int(x) for x in item["option_token_ids"]]
            batch["y_presented"] = int(item["y_presented"])
        elif row_type == "lm":
            labels = torch.tensor([item["labels"]], dtype=torch.long)
            if labels.shape != ids.shape or not (labels != LABEL_IGNORE_INDEX).any():
                raise ValueError(f"Invalid LM row labels on {item.get('row_id')}")
            batch["labels"] = labels
        else:
            raise ValueError(f"Unknown row_type: {row_type}")
        return batch

    class Stage25DirectOptionSFTTrainer(DistributedSFTTrainer):
        RECORDS_LOSS_METRICS = False

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False
            self.brier_weight = float(brier_weight)
            self._microstep_idx = 0
            self._direct_steps = 0
            self._lm_steps = 0

        def _get_train_sampler(self, train_dataset=None):
            ds = self.train_dataset if train_dataset is None else train_dataset
            return SequentialSampler(ds) if ds is not None else None

        def _verify_rank_sync(self, row_type: str) -> None:
            self._microstep_idx += 1
            if not dist.is_initialized():
                return
            if self._microstep_idx <= 16 or (self._microstep_idx % 64 == 0):
                flags = [None] * dist.get_world_size()
                dist.all_gather_object(flags, row_type)
                if len(set(flags)) != 1:
                    raise RuntimeError(
                        f"Stage 2.5 microstep {self._microstep_idx} rank desync: row_types={flags}"
                    )

        def _forward_last_logits(self, model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            try:
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1)
                return out.logits[:, -1, :]
            except TypeError:
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                return out.logits[:, -1, :]

        def _forward_tail_ce(
            self, model, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
        ) -> torch.Tensor:
            active = labels[0] != LABEL_IGNORE_INDEX
            first_sup = int(active.nonzero(as_tuple=False)[0].item()) if active.any() else labels.size(1)
            tail_len = max(1, int(labels.size(1)) - first_sup)
            keep = min(int(input_ids.size(1)), tail_len + 1)
            try:
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=keep)
                logits_tail = out.logits
                if logits_tail.size(1) == keep:
                    return compute_lm_assistant_loss(logits_tail, labels[:, -keep:])
                return compute_lm_assistant_loss(logits_tail, labels)
            except TypeError:
                out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                return compute_lm_assistant_loss(out.logits, labels)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            row_type = str(inputs.pop("row_type"))
            loss_weight = float(inputs.pop("loss_weight"))
            inputs.pop("raw_weight", None)
            self._verify_rank_sync(row_type)

            if row_type == "direct":
                self._direct_steps += 1
                last_logits = self._forward_last_logits(model, inputs["input_ids"], inputs["attention_mask"])
                loss, _ = compute_direct_option_loss(
                    last_logits,
                    inputs["option_token_ids"],
                    int(inputs["y_presented"]),
                    brier_weight=self.brier_weight,
                )
            elif row_type == "lm":
                self._lm_steps += 1
                loss = self._forward_tail_ce(model, inputs["input_ids"], inputs["attention_mask"], inputs["labels"])
            else:
                raise ValueError(f"Unsupported row_type: {row_type}")

            scaled = loss * loss_weight
            return (scaled, None) if return_outputs else scaled

    def _snapshot_frozen_routers(model) -> dict[str, torch.Tensor]:
        snap: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if ".router." in name or ".gate." in name:
                if param.requires_grad or param.grad is not None:
                    raise RuntimeError(f"Router parameter must stay frozen: {name}")
                x = param.detach()
                x = x.to_local() if hasattr(x, "to_local") else x
                snap[name] = x.contiguous().cpu().clone()
        return snap

    def _load_ds(*args, **kwargs):
        ds = Dataset.from_list(rows)
        return ({"train": ds}, False), False

    sft.load_script_datasets = _load_ds
    sft._prepare_text_data = lambda ds, *a, **kw: (ds["train"], None, None, _collate_stage25)
    sft.DistributedSFTTrainer = Stage25DirectOptionSFTTrainer
    orig_run = sft.run_trainer

    def _wrapped_run(trainer, context, **kw):
        before_routers = _snapshot_frozen_routers(trainer.model)
        expected_live_routers = int(spec.get("expected_router_params_live", spec["expected_router_tensors"]))
        if expected_live_routers and len(before_routers) != expected_live_routers:
            raise RuntimeError(
                f"Expected {expected_live_routers} frozen router shards, got {len(before_routers)}"
            )
        for name, param in trainer.model.named_parameters():
            if any(k in name for k in ("embed_tokens", "embeddings", "lm_head", ".router.", ".gate.", ".experts.")):
                if param.requires_grad:
                    raise RuntimeError(f"Prohibited trainable parameter: {name}")
        orig_run(trainer, context, **kw)
        after_routers = _snapshot_frozen_routers(trainer.model)
        for k, prev in before_routers.items():
            cur = after_routers[k]
            if not torch.equal(prev.reshape(-1).view(torch.uint8), cur.reshape(-1).view(torch.uint8)):
                raise RuntimeError(f"Router tensor mutated during training: {k}")
        adapter_out = out_dir / "adapter"
        trainer.save_model(str(adapter_out))
        barrier()
        if is_global_main_process():
            (out_dir / "train_receipt.json").write_text(
                json.dumps(
                    {
                        "track": track,
                        "lora_scope": lora_scope,
                        "global_steps": int(trainer.state.global_step),
                        "direct_microsteps_rank0": int(trainer._direct_steps),
                        "lm_microsteps_rank0": int(trainer._lm_steps),
                        "brier_weight": float(brier_weight),
                        "router_shards_unchanged": len(before_routers),
                        "adapter_dir": str(adapter_out),
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    sft.run_trainer = _wrapped_run
    sys.argv = [sys.argv[0], str(train_yaml)]
    sft.with_distributed_teardown(sft.main)()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", required=True, choices=sorted(TRACK_TRAIN_SPECS))
    ap.add_argument("--lora-scope", default="standard", choices=("standard", "attn-only"))
    ap.add_argument("--base-model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--brier-weight", type=float, default=0.25)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--worker-train", action="store_true")
    ap.add_argument("--worker-merge", action="store_true")
    ap.add_argument("--train-yaml", default=None)
    ap.add_argument("--write-config", action="store_true", help="Write train.yaml to --out-dir and exit")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    spec = TRACK_TRAIN_SPECS[args.track]
    out_dir = Path(args.out_dir)
    dataset_path = Path(args.dataset or (DEFAULT_DATA_DIR / spec["default_dataset_name"]))

    if args.worker_train:
        train_yaml = Path(args.train_yaml) if args.train_yaml else (out_dir / "train.yaml")
        run_halo_worker_train(
            track=args.track,
            train_yaml=train_yaml,
            dataset_path=dataset_path,
            out_dir=out_dir,
            brier_weight=float(args.brier_weight),
            lora_scope=str(args.lora_scope),
        )
        return 0

    if args.worker_merge:
        receipt = merge_lora_adapter_cpu(
            track=args.track,
            base_model_dir=Path(args.base_model_dir),
            adapter_dir=out_dir / "adapter",
            merged_out_dir=out_dir / "merged",
            lora_scope=str(args.lora_scope),
        )
        print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = build_train_yaml_dict(
        args.track,
        model_path=args.base_model_dir,
        output_dir=str(out_dir / "checkpoints"),
        dataset_path=str(dataset_path),
        lora_scope=str(args.lora_scope),
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        seed=int(args.seed),
    )
    train_yaml_path = out_dir / "train.yaml"
    train_yaml_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote Stage 2.5 config: {train_yaml_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
