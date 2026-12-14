#!/usr/bin/env python3
"""Containerized 1x H200 Stage 2 ft-inkling v2 trainer & minute-94 dev_s25 gate.

Modes:
  --mode train    : Loads Inkling-2-Mini-Base + trainable AX rank-16 adapter -> Stage A (6,114 EOS-fixed SFT,
                    339 updates, LR 2e-5) -> frozen Stage-A ref pass (1,332 views) -> Stage B (1,332 views,
                    91 updates, LR 2e-6, Brier + 0.20*NLL + 0.15*KL) -> saves final_adapter + train_receipt.json.
                    Strictly mounts ZERO dev_s25 or 2026 files!
  --mode dev-gate : Loads Inkling-2-Mini-Base + final_adapter (read-only) -> scores strictly dev_s25 (2,571 rows
                    = 857 endpoints x 3 seeds) -> compares 3-seed mean AUROC vs 0.625128 with trial-clustered
                    paired 95% CI -> seals dev_gate_receipt.json (exit 0 if qualified, exit 10 if rejected).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from stage2_core import (
    ADAMW_BETAS,
    ADAMW_EPS,
    AX_ADAPTER_SHA,
    AX_INIT_DEV_AUROC,
    EOS,
    EXPECTED_DEV_ANTITHETIC_ROWS,
    EXPECTED_RL_ROWS,
    EXPECTED_RL_UPDATES,
    EXPECTED_SFT_ROWS,
    EXPECTED_SFT_UPDATES,
    EY_RL_SHA,
    GRAD_CLIP,
    INCUMBENT_DEV_AUROC,
    LETTERS,
    LIMIT,
    MODEL,
    PAIRED_CI_LO_FLOOR,
    PROMOTION_DEV_AUROC_FLOOR,
    RANK16_PARAMS,
    RANK16_TENSORS,
    REVISION,
    SEEDS,
    STAGE_A_LR,
    STAGE_B_KL_BETA,
    STAGE_B_LR,
    STAGE_B_NLL_WEIGHT,
    TOKENIZER_SHA,
    TRAIN_SEED,
    WEIGHT_DECAY,
    antithetic_dev_s25_summary,
    digest,
    dump_json,
    load_jsonl,
    load_release,
    load_tokenizer,
    need,
    option_loss,
    paired_dev_s25_summary,
    positions,
    read_json,
    sequence_batches,
    unique_inputs,
    updates,
    validate_rank16,
)

EXIT_DEV_GATE_REJECTED = 10
EXIT_WALL_CLOCK_ABORT = 12


class WallClockGuard:
    """Enforces IC2's minute-94 hard stop at Stage A update 25, Stage A->B boundary, and Stage B update 25.

    No partial checkpoint substitutes if projected finish exceeds deadline_s.
    """

    def __init__(
        self,
        *,
        deadline_s: float = 5640.0,
        prior_elapsed_s: float = 0.0,
        save_buffer_s: float = 120.0,
        ref_to_train_speed_ratio: float = 4.0,
    ) -> None:
        self.deadline_s = float(deadline_s)
        self.prior_elapsed_s = float(prior_elapsed_s)
        self.save_buffer_s = float(save_buffer_s)
        self.ref_to_train_speed_ratio = float(ref_to_train_speed_ratio)
        self.checks: list[dict[str, Any]] = []

    def check_stage_a_step25(
        self,
        *,
        process_elapsed_s: float,
        stage_a_elapsed_s: float,
        done_sft_padded_tokens: int,
        total_sft_padded_tokens: int,
        total_rl_padded_tokens: int,
    ) -> tuple[bool, dict[str, Any]]:
        total_elapsed = self.prior_elapsed_s + process_elapsed_s
        tok_s = done_sft_padded_tokens / max(stage_a_elapsed_s, 1e-6)
        rem_sft_s = max(0, total_sft_padded_tokens - done_sft_padded_tokens) / tok_s
        est_ref_s = total_rl_padded_tokens / (self.ref_to_train_speed_ratio * tok_s)
        est_rl_s = total_rl_padded_tokens / tok_s
        projected_finish_s = total_elapsed + rem_sft_s + est_ref_s + est_rl_s + self.save_buffer_s
        ok = projected_finish_s <= self.deadline_s
        rec = {
            "checkpoint": "stage_a_update_25",
            "total_elapsed_s": round(total_elapsed, 2),
            "stage_a_elapsed_s": round(stage_a_elapsed_s, 2),
            "measured_train_tok_s": round(tok_s, 1),
            "est_remaining_sft_s": round(rem_sft_s, 1),
            "est_ref_pass_s": round(est_ref_s, 1),
            "est_stage_b_s": round(est_rl_s, 1),
            "projected_finish_s": round(projected_finish_s, 1),
            "deadline_s": round(self.deadline_s, 1),
            "ok": ok,
        }
        self.checks.append(rec)
        return ok, rec

    def check_stage_boundary(
        self,
        *,
        process_elapsed_s: float,
        stage_a_elapsed_s: float,
        total_sft_padded_tokens: int,
        total_rl_padded_tokens: int,
        ref_pass_done: bool = False,
        ref_pass_elapsed_s: float = 0.0,
    ) -> tuple[bool, dict[str, Any]]:
        total_elapsed = self.prior_elapsed_s + process_elapsed_s
        tok_s = total_sft_padded_tokens / max(stage_a_elapsed_s, 1e-6)
        est_ref_s = 0.0 if ref_pass_done else total_rl_padded_tokens / (self.ref_to_train_speed_ratio * tok_s)
        est_rl_s = total_rl_padded_tokens / tok_s
        projected_finish_s = total_elapsed + est_ref_s + est_rl_s + self.save_buffer_s
        ok = projected_finish_s <= self.deadline_s
        rec = {
            "checkpoint": "after_ref_pass" if ref_pass_done else "stage_a_to_b_boundary",
            "total_elapsed_s": round(total_elapsed, 2),
            "stage_a_elapsed_s": round(stage_a_elapsed_s, 2),
            "ref_pass_elapsed_s": round(ref_pass_elapsed_s, 2),
            "measured_stage_a_tok_s": round(tok_s, 1),
            "est_ref_pass_s": round(est_ref_s, 1),
            "est_stage_b_s": round(est_rl_s, 1),
            "projected_finish_s": round(projected_finish_s, 1),
            "deadline_s": round(self.deadline_s, 1),
            "ok": ok,
        }
        self.checks.append(rec)
        return ok, rec

    def check_stage_b_step25(
        self,
        *,
        process_elapsed_s: float,
        stage_b_elapsed_s: float,
        done_rl_padded_tokens: int,
        total_rl_padded_tokens: int,
    ) -> tuple[bool, dict[str, Any]]:
        total_elapsed = self.prior_elapsed_s + process_elapsed_s
        tok_s = done_rl_padded_tokens / max(stage_b_elapsed_s, 1e-6)
        rem_rl_s = max(0, total_rl_padded_tokens - done_rl_padded_tokens) / tok_s
        projected_finish_s = total_elapsed + rem_rl_s + self.save_buffer_s
        ok = projected_finish_s <= self.deadline_s
        rec = {
            "checkpoint": "stage_b_update_25",
            "total_elapsed_s": round(total_elapsed, 2),
            "stage_b_elapsed_s": round(stage_b_elapsed_s, 2),
            "measured_stage_b_tok_s": round(tok_s, 1),
            "est_remaining_stage_b_s": round(rem_rl_s, 1),
            "projected_finish_s": round(projected_finish_s, 1),
            "deadline_s": round(self.deadline_s, 1),
            "ok": ok,
        }
        self.checks.append(rec)
        return ok, rec


def _padded_tokens_of_group(group: list[list[dict[str, Any]]]) -> int:
    return sum(len(b) * max(len(r["ids"]) for r in b) for b in group)


def project(model, batch: list[dict[str, Any]], targets: bool):
    """Gather before lm_head, preserving release logit soft cap (exact EY worker semantics)."""
    import torch
    from torch.nn import functional as F

    base = model.get_base_model()
    device = next(model.parameters()).device
    width = max(len(r["ids"]) for r in batch)
    need(0 < width <= LIMIT, "sequence size")
    x = torch.tensor(
        [r["ids"] + [0] * (width - len(r["ids"])) for r in batch], device=device
    )
    h = base.model(input_ids=x, use_cache=False).last_hidden_state
    if targets:
        pos = [positions(r) for r in batch]
        need(
            all(
                p and 0 < min(p) <= max(p) < len(r["ids"])
                for p, r in zip(pos, batch, strict=True)
            ),
            "sparse positions",
        )
        row = torch.tensor([i for i, p in enumerate(pos) for _ in p], device=device)
        col = torch.tensor([j for p in pos for j in p], device=device)
        z = base.logit_softcap(base.lm_head(h[row, col - 1]).float())
        return (-F.cross_entropy(z, x[row, col], reduction="none")).split(
            list(map(len, pos))
        )
    last_h = h[
        torch.arange(len(batch), device=device), [len(r["ids"]) - 1 for r in batch]
    ]
    z = base.logit_softcap(base.lm_head(last_h).float())
    return z[:, list(LETTERS)]


def load_trainable_ax_adapter(base, init_adapter: Path):
    """Load AX rank-16 supervised adapter as trainable FP32 tensors with bit-exact check."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open

    weights_path = init_adapter / "adapter_model.safetensors"
    cfg_path = init_adapter / "adapter_config.json"
    need(weights_path.is_file() and cfg_path.is_file(), f"missing AX adapter files in {init_adapter}")
    got_sha = digest(weights_path)
    need(got_sha == AX_ADAPTER_SHA, f"AX adapter SHA-256 mismatch: {got_sha} != {AX_ADAPTER_SHA}")

    cfg = read_json(cfg_path)
    need(
        cfg.get("base_model_name_or_path") == MODEL
        and cfg.get("revision") in (None, REVISION)
        and cfg.get("peft_type") == "LORA"
        and cfg.get("r") == 16
        and cfg.get("lora_alpha") == 32
        and float(cfg.get("lora_dropout", -1)) == 0.0
        and cfg.get("bias") == "none",
        f"unexpected AX adapter_config.json: {cfg}",
    )

    model = PeftModel.from_pretrained(
        base, str(init_adapter), local_files_only=True, is_trainable=True
    )

    # Guarantee FP32 precision for all 528 LoRA tensors and exact bit-for-bit match with AX safetensors.
    with safe_open(str(weights_path), framework="pt", device="cpu") as saved:
        saved_keys = set(saved.keys())
        need(len(saved_keys) == RANK16_TENSORS, f"expected {RANK16_TENSORS} AX tensors, got {len(saved_keys)}")

        # If any trainable LoRA parameter was initialized in non-FP32, promote to FP32 and copy exact tensor.
        live_before = get_peft_model_state_dict(model, save_embedding_layers=False)
        need(set(live_before.keys()) == saved_keys, "AX adapter key set mismatch")
        if any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
            for n, p in model.named_parameters():
                if p.requires_grad:
                    p.data = p.data.to(torch.float32)
            # Re-copy exact FP32 weights from safetensors into each LoRA parameter.
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    continue
                st_key = name.replace(".default.", ".")
                need(st_key in saved_keys, f"missing safetensor key for {name} -> {st_key}")
                orig = saved.get_tensor(st_key).to(dtype=torch.float32, device=param.device)
                param.data.copy_(orig)

        live = get_peft_model_state_dict(model, save_embedding_layers=False)
        need(set(live.keys()) == saved_keys, "live adapter keys mismatch")
        for key, weight in live.items():
            orig = saved.get_tensor(key)
            need(
                weight.dtype == torch.float32
                and orig.dtype == torch.float32
                and torch.equal(weight.detach().cpu(), orig),
                f"AX initial weight bit-exact mismatch on {key}",
            )

    coverage = validate_rank16(model)
    return model, coverage


def save_verified_adapter(model, dest: Path) -> dict[str, Any]:
    """Save final rank-16 adapter, stamp base/revision, and verify 528 FP32 finite tensors."""
    import torch
    from safetensors import safe_open

    dest.mkdir(parents=True, exist_ok=True)
    active = model.active_adapter
    model.save_pretrained(dest, selected_adapters=[active], save_embedding_layers=False)
    folder = dest if active == "default" else dest / active
    cfg_path = folder / "adapter_config.json"
    cfg = read_json(cfg_path)
    cfg.update(base_model_name_or_path=MODEL, revision=REVISION)
    cfg_path.write_text(dump_json(cfg), encoding="utf-8")

    weights_path = folder / "adapter_model.safetensors"
    need(weights_path.is_file(), "saved adapter_model.safetensors missing")
    total_params = 0
    dtypes = set()
    with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
        keys = list(sf.keys())
        need(len(keys) == RANK16_TENSORS, f"saved tensor count {len(keys)} != {RANK16_TENSORS}")
        for k in keys:
            t = sf.get_tensor(k)
            need(torch.isfinite(t).all().item(), f"non-finite saved tensor {k}")
            dtypes.add(str(t.dtype))
            total_params += t.numel()
    need(total_params == RANK16_PARAMS, f"saved params {total_params} != {RANK16_PARAMS}")
    out_sha = digest(weights_path)
    need(out_sha != AX_ADAPTER_SHA, "final adapter identical to initial AX adapter (no training update)")
    return {
        "adapter_dir": str(folder),
        "adapter_model_sha256": out_sha,
        "adapter_config_sha256": digest(cfg_path),
        "tensors": RANK16_TENSORS,
        "parameters": total_params,
        "dtypes": sorted(dtypes),
    }


def _verify_train_dir_clean(train_dir: Path) -> dict[str, Any]:
    """Ensure training directory contains ONLY pre-2025 training files (zero dev/2026 leakage)."""
    allowed = {"sft_v2_eos.jsonl", "rl.jsonl", "train_manifest.json"}
    present = {p.name for p in train_dir.iterdir()}
    extra = sorted(present - allowed)
    missing = sorted(allowed - present)
    need(not extra, f"FORBIDDEN extra files in train_dir (zero-leakage guard): {extra}")
    need(not missing, f"missing required train_dir files: {missing}")

    manifest = read_json(train_dir / "train_manifest.json")
    sft_sha = digest(train_dir / "sft_v2_eos.jsonl")
    rl_sha = digest(train_dir / "rl.jsonl")
    need(sft_sha == manifest["files"]["sft_v2_eos.jsonl"]["sha256"], "sft_v2_eos.jsonl sha mismatch")
    need(rl_sha == manifest["files"]["rl.jsonl"]["sha256"] == EY_RL_SHA, "rl.jsonl sha mismatch")
    return manifest


def run_train(args: argparse.Namespace) -> int:
    import torch

    t0 = time.monotonic()
    need(
        torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and ("H200" in torch.cuda.get_device_name(0) or "H100" in torch.cuda.get_device_name(0)),
        f"expected 1x H200 or 1x H100 GPU, got count={torch.cuda.device_count()} name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}",
    )
    torch.manual_seed(TRAIN_SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / "train_receipt.json"

    train_manifest = _verify_train_dir_clean(args.train_dir)
    base_dir = Path(args.base_dir)
    load_tokenizer(base_dir / "tokenizer.json")
    base_cfg = read_json(base_dir / "config.json")
    need(
        base_cfg.get("eos_token_id") == EOS
        and base_cfg.get("architectures") == ["Inkling2LoopForConditionalGeneration"],
        "base model config mismatch",
    )

    sft_rows = load_jsonl(args.train_dir / "sft_v2_eos.jsonl")
    rl_rows = load_jsonl(args.train_dir / "rl.jsonl")
    need(len(sft_rows) == EXPECTED_SFT_ROWS, f"expected {EXPECTED_SFT_ROWS} SFT rows, got {len(sft_rows)}")
    need(len(rl_rows) == EXPECTED_RL_ROWS, f"expected {EXPECTED_RL_ROWS} RL rows, got {len(rl_rows)}")
    for r in sft_rows:
        need(
            len(r["ids"]) <= LIMIT
            and len(r["spans"]) >= 1
            and all(0 < lo < hi <= len(r["ids"]) and r["ids"][hi - 1] == EOS for lo, hi in r["spans"]),
            f"EOS invariant violated on row {r.get('id')}",
        )

    sft_groups = list(updates(sft_rows, "sft"))
    rl_groups = list(updates(rl_rows, "rl"))
    need(len(sft_groups) == EXPECTED_SFT_UPDATES, f"expected {EXPECTED_SFT_UPDATES} SFT updates, got {len(sft_groups)}")
    need(len(rl_groups) == EXPECTED_RL_UPDATES, f"expected {EXPECTED_RL_UPDATES} RL updates, got {len(rl_groups)}")
    total_sft_padded = sum(_padded_tokens_of_group(g) for g in sft_groups)
    total_rl_padded = sum(_padded_tokens_of_group(g) for g in rl_groups)

    t_load0 = time.monotonic()
    base = load_release(base_dir, cuda=True)
    model, lora_coverage = load_trainable_ax_adapter(base, args.init_adapter)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    load_elapsed_s = time.monotonic() - t_load0

    guard = WallClockGuard(
        deadline_s=args.train_deadline_s,
        prior_elapsed_s=args.prior_elapsed_s,
    )

    receipt: dict[str, Any] = {
        "schema": "ft_inkling_v2_stage2_train_receipt_v1",
        "status": "RUNNING",
        "model": MODEL,
        "revision": REVISION,
        "device": torch.cuda.get_device_name(0),
        "train_seed": TRAIN_SEED,
        "init_adapter_sha256": AX_ADAPTER_SHA,
        "lora_coverage": lora_coverage,
        "inputs": train_manifest["files"],
        "load_elapsed_s": round(load_elapsed_s, 2),
        "prior_elapsed_s": round(args.prior_elapsed_s, 2),
        "train_deadline_s": round(args.train_deadline_s, 2),
        "wall_clock_checks": [],
    }
    print(dump_json({"event": "loaded", "load_elapsed_s": round(load_elapsed_s, 2), "lora": lora_coverage}), flush=True)

    def _abort(status_label: str, check_rec: dict[str, Any]) -> int:
        receipt["status"] = status_label
        receipt["wall_clock_checks"] = guard.checks
        receipt["abort_reason"] = check_rec
        receipt["total_process_elapsed_s"] = round(time.monotonic() - t0, 2)
        receipt["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
        receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(dump_json({"event": status_label, **check_rec}), flush=True)
        return EXIT_WALL_CLOCK_ABORT

    params = [p for p in model.parameters() if p.requires_grad]
    need(len(params) == RANK16_TENSORS, "trainable param tensor count mismatch")

    # ---------------- Stage A: EOS-corrected Supervised Continuation ----------------
    t_a0 = time.monotonic()
    opt_a = torch.optim.AdamW(
        params, lr=STAGE_A_LR, betas=ADAMW_BETAS, eps=ADAMW_EPS, weight_decay=WEIGHT_DECAY
    )
    model.train()
    stage_a_losses: list[float] = []
    stage_a_seen = 0
    done_sft_padded = 0
    for step, group in enumerate(sft_groups, 1):
        opt_a.zero_grad(set_to_none=True)
        size = sum(len(b) for b in group)
        stage_a_seen += size
        step_loss = 0.0
        for batch in group:
            terms = []
            for r, logp in zip(batch, project(model, batch, targets=True), strict=True):
                terms.append(-float(r["weight"]) * logp.mean())
            loss = sum(terms) / size
            loss.backward()
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP, error_if_nonfinite=True)
        opt_a.step()
        need(math.isfinite(step_loss), f"non-finite Stage A loss at step {step}")
        stage_a_losses.append(step_loss)
        done_sft_padded += _padded_tokens_of_group(group)

        if step == 25:
            ok, chk = guard.check_stage_a_step25(
                process_elapsed_s=time.monotonic() - t0,
                stage_a_elapsed_s=time.monotonic() - t_a0,
                done_sft_padded_tokens=done_sft_padded,
                total_sft_padded_tokens=total_sft_padded,
                total_rl_padded_tokens=total_rl_padded,
            )
            print(dump_json({"event": "guard_check", **chk}), flush=True)
            if not ok:
                return _abort("ABORTED_WALL_CLOCK_GUARD_STAGE_A_STEP25", chk)
        if step % 25 == 0 or step == len(sft_groups):
            print(
                dump_json(
                    {
                        "stage": "stage_a_sft",
                        "step": step,
                        "total_steps": len(sft_groups),
                        "loss": round(step_loss, 6),
                        "elapsed_s": round(time.monotonic() - t0, 1),
                    }
                ),
                flush=True,
            )

    need(stage_a_seen == EXPECTED_SFT_ROWS, "incomplete Stage A rows")
    opt_a.zero_grad(set_to_none=True)
    del opt_a
    model.eval()
    stage_a_elapsed_s = time.monotonic() - t_a0
    receipt["stage_a"] = {
        "lr": STAGE_A_LR,
        "updates": len(stage_a_losses),
        "examples": stage_a_seen,
        "padded_tokens": total_sft_padded,
        "elapsed_s": round(stage_a_elapsed_s, 2),
        "tokens_per_s": round(total_sft_padded / max(stage_a_elapsed_s, 1e-6), 1),
        "mean_loss": round(sum(stage_a_losses) / len(stage_a_losses), 6),
        "first_loss": round(stage_a_losses[0], 6),
        "last_loss": round(stage_a_losses[-1], 6),
        "losses": [round(x, 6) for x in stage_a_losses],
    }

    # Wall-clock guard at Stage A -> Stage B boundary.
    ok, chk = guard.check_stage_boundary(
        process_elapsed_s=time.monotonic() - t0,
        stage_a_elapsed_s=stage_a_elapsed_s,
        total_sft_padded_tokens=total_sft_padded,
        total_rl_padded_tokens=total_rl_padded,
        ref_pass_done=False,
    )
    print(dump_json({"event": "guard_check", **chk}), flush=True)
    if not ok:
        return _abort("ABORTED_WALL_CLOCK_GUARD_STAGE_BOUNDARY", chk)

    # ---------------- Reference Pass: Cache Frozen Stage-A Option Logits ----------------
    t_ref0 = time.monotonic()
    model.eval()
    with torch.no_grad():
        for group in rl_groups:
            for batch in group:
                logits_ref = project(model, batch, targets=False)
                for r, v in zip(batch, logits_ref, strict=True):
                    r["ref"] = v[: r["k"]].detach().cpu().clone()
    ref_elapsed_s = time.monotonic() - t_ref0
    receipt["ref_pass"] = {
        "examples": EXPECTED_RL_ROWS,
        "padded_tokens": total_rl_padded,
        "elapsed_s": round(ref_elapsed_s, 2),
        "tokens_per_s": round(total_rl_padded / max(ref_elapsed_s, 1e-6), 1),
    }
    print(dump_json({"event": "ref_pass_done", **receipt["ref_pass"]}), flush=True)

    ok, chk = guard.check_stage_boundary(
        process_elapsed_s=time.monotonic() - t0,
        stage_a_elapsed_s=stage_a_elapsed_s,
        total_sft_padded_tokens=total_sft_padded,
        total_rl_padded_tokens=total_rl_padded,
        ref_pass_done=True,
        ref_pass_elapsed_s=ref_elapsed_s,
    )
    print(dump_json({"event": "guard_check", **chk}), flush=True)
    if not ok:
        return _abort("ABORTED_WALL_CLOCK_GUARD_POST_REF", chk)

    # ---------------- Stage B: Direct Probability Training ----------------
    t_b0 = time.monotonic()
    opt_b = torch.optim.AdamW(
        params, lr=STAGE_B_LR, betas=ADAMW_BETAS, eps=ADAMW_EPS, weight_decay=WEIGHT_DECAY
    )
    model.train()
    stage_b_losses: list[float] = []
    stage_b_seen = 0
    kl_sum = 0.0
    done_rl_padded = 0
    for step, group in enumerate(rl_groups, 1):
        opt_b.zero_grad(set_to_none=True)
        size = sum(len(b) for b in group)
        stage_b_seen += size
        step_loss = 0.0
        for batch in group:
            k = batch[0]["k"]
            need(all(r["k"] == k for r in batch), "mixed k in RL microbatch")
            z = project(model, batch, targets=False)[:, :k]
            ref = torch.stack([r["ref"] for r in batch]).to(z.device)
            y = torch.tensor([r["y"] for r in batch], device=z.device)
            terms, kl = option_loss(z, ref, y, beta=STAGE_B_KL_BETA, nll_weight=STAGE_B_NLL_WEIGHT)
            loss = terms.sum() / size
            loss.backward()
            step_loss += float(loss.detach().item())
            kl_sum += float(kl.detach().sum().item())
        torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP, error_if_nonfinite=True)
        opt_b.step()
        need(math.isfinite(step_loss), f"non-finite Stage B loss at step {step}")
        stage_b_losses.append(step_loss)
        done_rl_padded += _padded_tokens_of_group(group)

        if step == 25:
            ok, chk = guard.check_stage_b_step25(
                process_elapsed_s=time.monotonic() - t0,
                stage_b_elapsed_s=time.monotonic() - t_b0,
                done_rl_padded_tokens=done_rl_padded,
                total_rl_padded_tokens=total_rl_padded,
            )
            print(dump_json({"event": "guard_check", **chk}), flush=True)
            if not ok:
                return _abort("ABORTED_WALL_CLOCK_GUARD_STAGE_B_STEP25", chk)
        if step % 25 == 0 or step == len(rl_groups):
            print(
                dump_json(
                    {
                        "stage": "stage_b_rl",
                        "step": step,
                        "total_steps": len(rl_groups),
                        "loss": round(step_loss, 6),
                        "mean_kl_so_far": round(kl_sum / stage_b_seen, 6),
                        "elapsed_s": round(time.monotonic() - t0, 1),
                    }
                ),
                flush=True,
            )

    need(stage_b_seen == EXPECTED_RL_ROWS, "incomplete Stage B rows")
    opt_b.zero_grad(set_to_none=True)
    del opt_b
    model.eval()
    stage_b_elapsed_s = time.monotonic() - t_b0
    receipt["stage_b"] = {
        "lr": STAGE_B_LR,
        "nll_weight": STAGE_B_NLL_WEIGHT,
        "kl_beta": STAGE_B_KL_BETA,
        "updates": len(stage_b_losses),
        "examples": stage_b_seen,
        "padded_tokens": total_rl_padded,
        "elapsed_s": round(stage_b_elapsed_s, 2),
        "tokens_per_s": round(total_rl_padded / max(stage_b_elapsed_s, 1e-6), 1),
        "mean_loss": round(sum(stage_b_losses) / len(stage_b_losses), 6),
        "mean_kl": round(kl_sum / stage_b_seen, 6),
        "first_loss": round(stage_b_losses[0], 6),
        "last_loss": round(stage_b_losses[-1], 6),
        "losses": [round(x, 6) for x in stage_b_losses],
    }

    # ---------------- Save Final Adapter & Seal Train Receipt ----------------
    saved = save_verified_adapter(model, args.out_dir / "final_adapter")
    receipt["status"] = "COMPLETED"
    receipt["final_adapter"] = saved
    receipt["wall_clock_checks"] = guard.checks
    receipt["total_process_elapsed_s"] = round(time.monotonic() - t0, 2)
    receipt["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated())
    receipt["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        dump_json(
            {
                "event": "train_completed",
                "adapter_model_sha256": saved["adapter_model_sha256"],
                "total_process_elapsed_s": receipt["total_process_elapsed_s"],
                "stage_a_mean_loss": receipt["stage_a"]["mean_loss"],
                "stage_b_mean_loss": receipt["stage_b"]["mean_loss"],
                "stage_b_mean_kl": receipt["stage_b"]["mean_kl"],
            }
        ),
        flush=True,
    )
    return 0


def _score_adapter_on_dev_rows(
    base,
    adapter_dir: Path,
    dev_rows: list[dict[str, Any]],
    uniq: list[dict[str, Any]],
    antithetic_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, str]:
    """Attach read-only adapter with bit-exact check, score dev_s25 + antithetic rows in one pass."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open

    weights_path = adapter_dir / "adapter_model.safetensors"
    adapter_sha = digest(weights_path)
    model = PeftModel.from_pretrained(
        base, str(adapter_dir), local_files_only=True, is_trainable=False
    ).eval()
    live = get_peft_model_state_dict(model, save_embedding_layers=False)
    with safe_open(str(weights_path), framework="pt", device="cpu") as sf:
        need(live and set(sf.keys()) == set(live), f"dev-gate adapter keys mismatch ({adapter_dir})")
        for name, weight in live.items():
            orig = sf.get_tensor(name)
            need(
                torch.equal(weight.detach().cpu().to(orig.dtype), orig),
                f"dev-gate adapter weight mismatch on {name}",
            )

    lookup: dict[tuple[int, ...], Any] = {}
    with torch.no_grad():
        for batch in sequence_batches(uniq, sparse=False):
            z_all = project(model, batch, targets=False).cpu().double()
            need(torch.isfinite(z_all).all().item(), "non-finite dev_s25 logits")
            for r, z in zip(batch, z_all, strict=True):
                lookup[tuple(r["ids"])] = z

    preds: list[dict[str, Any]] = []
    for r in dev_rows:
        order = r["order"]
        k = len(order)
        q = lookup[tuple(r["ids"])][:k].softmax(-1).tolist()
        p = [q[order.index(i)] for i in range(k)]
        preds.append(
            {
                "id": r["id"],
                "task": r["task"],
                "nct": r["nct"],
                "y": r["y"],
                "seed": r["seed"],
                "p": p,
            }
        )

    anti_preds: list[dict[str, Any]] | None = None
    if antithetic_rows is not None:
        anti_preds = []
        for r in antithetic_rows:
            order = r["order"]
            k = len(order)
            q = lookup[tuple(r["ids"])][:k].softmax(-1).tolist()
            p = [q[order.index(i)] for i in range(k)]
            anti_preds.append(
                {
                    "id": r["id"],
                    "task": r["task"],
                    "nct": r["nct"],
                    "y": r["y"],
                    "k": k,
                    "view": r["view"],
                    "order": order,
                    "p": p,
                }
            )

    if hasattr(model, "unload"):
        model.unload()
    del model
    torch.cuda.empty_cache()
    return preds, anti_preds, adapter_sha


def run_dev_gate(args: argparse.Namespace) -> int:
    """Locked dev_s25 gate across seeds 42, 123, 2026 + antithetic option-swap averaging (zero 2026 data).

    Gates strictly against max(v1_incumbent_dev_s25, starting_ax_adapter_dev_s25) using
    paired trial-clustered bootstrap 95% confidence bounds AND verifies order-invariant
    antithetic option-swap averaging (S48 Fix #3).
    """
    import torch

    t0 = time.monotonic()
    need(
        torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and ("H200" in torch.cuda.get_device_name(0) or "H100" in torch.cuda.get_device_name(0)),
        "expected 1x H200 or 1x H100 GPU for dev gate",
    )
    torch.manual_seed(TRAIN_SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dev_rows = load_jsonl(args.dev_file)
    need(
        len(dev_rows) == 2571
        and all(r["task"] == "dev_s25" for r in dev_rows)
        and {r["seed"] for r in dev_rows} == set(SEEDS),
        f"dev_file must contain strictly 2571 dev_s25 rows, got {len(dev_rows)}",
    )
    anti_rows = load_jsonl(args.antithetic_dev_file) if args.antithetic_dev_file else None
    if anti_rows is not None:
        need(
            len(anti_rows) == EXPECTED_DEV_ANTITHETIC_ROWS
            and all(r["task"] == "dev_s25" for r in anti_rows),
            f"antithetic_dev_file must contain strictly {EXPECTED_DEV_ANTITHETIC_ROWS} dev_s25 rows, got {len(anti_rows)}",
        )
    inc_rows = load_jsonl(args.incumbent_dev_file) if args.incumbent_dev_file else None
    if inc_rows is not None:
        need(
            len(inc_rows) == 2571 and all(r["task"] == "dev_s25" for r in inc_rows),
            "incumbent_dev_file must contain strictly 2571 dev_s25 rows",
        )
    init_rows = load_jsonl(args.init_dev_file) if args.init_dev_file else None
    if init_rows is not None:
        init_rows = [r for r in init_rows if r.get("task") == "dev_s25"]
        need(
            len(init_rows) == 2571,
            f"init_dev_file must contain strictly 2571 dev_s25 rows, got {len(init_rows)}",
        )

    base_dir = Path(args.base_dir)
    load_tokenizer(base_dir / "tokenizer.json")
    base = load_release(base_dir, cuda=True)
    # Deduplicate shared prompts across dev_rows + antithetic_rows for minimal extra GPU cost.
    uniq = unique_inputs(dev_rows + (anti_rows or []))

    adapter_dir = Path(args.adapter_dir)
    preds, anti_preds, adapter_sha = _score_adapter_on_dev_rows(
        base, adapter_dir, dev_rows, uniq, antithetic_rows=anti_rows
    )

    init_adapter_sha = None
    init_pred_path = None
    init_anti_preds = None
    if args.init_adapter is not None and (init_rows is None or anti_rows is not None):
        # Score the starting AX adapter live on the exact same base & dev_s25 (+ antithetic) rows.
        live_init_rows, init_anti_preds, init_adapter_sha = _score_adapter_on_dev_rows(
            base, Path(args.init_adapter), dev_rows, uniq, antithetic_rows=anti_rows
        )
        if init_rows is None:
            init_rows = live_init_rows
            init_pred_path = args.out_dir / "init_dev_s25_predictions.jsonl"
            init_pred_path.write_text("".join(dump_json(r) + "\n" for r in init_rows), encoding="utf-8")

    summary = paired_dev_s25_summary(
        preds,
        inc_rows,
        init_rows,
        bootstrap_B=2000,
        bootstrap_seed=2026,
        ci_lo_min=PAIRED_CI_LO_FLOOR,
    )
    anti_summary = None
    anti_pred_path = None
    if anti_preds is not None:
        anti_pred_path = args.out_dir / "dev_s25_antithetic_predictions.jsonl"
        anti_pred_path.write_text("".join(dump_json(r) + "\n" for r in anti_preds), encoding="utf-8")
        anti_summary = antithetic_dev_s25_summary(
            anti_preds,
            init_anti_preds,
            bootstrap_B=2000,
            bootstrap_seed=2026,
            ci_lo_min=PAIRED_CI_LO_FLOOR,
        )
        summary["antithetic_dev_s25"] = anti_summary
        if init_anti_preds is not None:
            anti_pair = anti_summary["paired_vs_ref"]
            summary["antithetic_gate_pass"] = bool(anti_pair["beats_ref"] and anti_pair["ci_pass"])
            summary["qualified"] = bool(summary["qualified"] and summary["antithetic_gate_pass"])

    pred_path = args.out_dir / "dev_s25_predictions.jsonl"
    pred_path.write_text("".join(dump_json(r) + "\n" for r in preds), encoding="utf-8")

    receipt = {
        "schema": "ft_inkling_v2_stage2_dev_gate_receipt_v3",
        "model": MODEL,
        "revision": REVISION,
        "adapter_dir": str(adapter_dir),
        "adapter_model_sha256": adapter_sha,
        "init_adapter_model_sha256": init_adapter_sha,
        "init_predictions_sha256": digest(init_pred_path) if init_pred_path else None,
        "dev_file_sha256": digest(args.dev_file),
        "antithetic_dev_file_sha256": digest(args.antithetic_dev_file) if args.antithetic_dev_file else None,
        "predictions_sha256": digest(pred_path),
        "antithetic_predictions_sha256": digest(anti_pred_path) if anti_pred_path else None,
        "predictions_count": len(preds),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "decision_rule": (
            f"dev_s25/2 3-seed mean AUROC > max(v1={INCUMBENT_DEV_AUROC}, init_adapter={AX_INIT_DEV_AUROC}) "
            f"AND paired trial-clustered 95% CI lo > {PAIRED_CI_LO_FLOOR} "
            f"AND antithetic option-swap AUROC > init_adapter (when antithetic views provided)"
        ),
        **summary,
    }
    (args.out_dir / "dev_gate_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(dump_json({"event": "dev_gate_complete", **summary, "elapsed_s": receipt["elapsed_s"]}), flush=True)
    if summary["qualified"] or args.allow_unqualified:
        return 0
    return EXIT_DEV_GATE_REJECTED


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", choices=["train", "dev-gate"], required=True)
    p.add_argument("--base-dir", type=Path, required=True, help="Local cached Inkling-2-Mini-Base snapshot dir")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for artifacts and receipts")
    # Train mode args
    p.add_argument("--train-dir", type=Path, default=None, help="Train-only payload dir (sft_v2_eos.jsonl, rl.jsonl, train_manifest.json)")
    p.add_argument("--init-adapter", type=Path, default=None, help="Starting AX rank-16 supervised adapter dir")
    p.add_argument("--train-deadline-s", type=float, default=6300.0, help="Hard wall-clock deadline in seconds (default 6300 = 105 min)")
    p.add_argument("--prior-elapsed-s", type=float, default=0.0, help="Seconds already spent in Stage 2 before trainer launch")
    # Dev-gate mode args
    p.add_argument("--adapter-dir", type=Path, default=None, help="Trained final_adapter dir to score on dev_s25")
    p.add_argument("--dev-file", type=Path, default=None, help="Strictly dev_s25.jsonl (2,571 rows)")
    p.add_argument("--antithetic-dev-file", type=Path, default=None, help="Strictly dev_s25_antithetic.jsonl (1,763 cyclic swap views)")
    p.add_argument("--incumbent-dev-file", type=Path, default=None, help="Certified v1 incumbent dev_s25 predictions for paired CI")
    p.add_argument("--init-dev-file", type=Path, default=None, help="Optional precomputed AX starting adapter dev_s25 predictions")
    p.add_argument("--allow-unqualified", action="store_true", help=f"Exit 0 even if dev_s25 gate fails (floor={PROMOTION_DEV_AUROC_FLOOR})")
    args = p.parse_args(argv)
    if args.mode == "train":
        if args.train_dir is None or args.init_adapter is None:
            p.error("--mode train requires --train-dir and --init-adapter")
    else:
        if args.adapter_dir is None or args.dev_file is None:
            p.error("--mode dev-gate requires --adapter-dir and --dev-file")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "train":
        return run_train(args)
    return run_dev_gate(args)


if __name__ == "__main__":
    raise SystemExit(main())
