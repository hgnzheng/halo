"""Shared deterministic primitives for Brev 1x H200 Stage 2 ft-inkling v2 continuation.

Strictly implements Mission IC2 Section 1 (rank-16 AX continuation -> Stage A EOS-corrected SFT
-> frozen Stage-A ref pass -> Stage B direct probability training -> dev_s25 gate).
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

MODEL = "thinkingmachines/Inkling-2-Mini-Base"
REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
AX_ADAPTER_SHA = "a1b659389f3724675a00587838cd2aeaa3d3f009aadc31e6f0cb0400eacbb760"
EY_RL_SHA = "0b1d53260cea540516aaecbce24bff945f874c348bf502a5902caa4335ccb7b7"
PROTOCOL_SHA = "df1bcdd5641f5e05111f4740506eb8104e61720d8263dcc78c4afc6dbed7a61f"
PANEL_400_SHA = "724f00969fb49c5279c70257ec5616b0d0dccbfb1989db6fe00aa08c417fc22c"
CLINICAL_INPUTS_SHA = "bba23c7f6f601b28c600ddcb185f4f187080ba3dea7b39f37d8364813f43b0a4"
HALO_BASE_COMMIT = "12fac07e14228bdd873c2dd06283f4f0325bb36f"
HALO_IMAGE = (
    "public.ecr.aws/whitecircle/halo"
    "@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
)

EOS = 199999
LIMIT = 8192
MAX_TURNS = 10
SEEDS = (42, 123, 2026)
LETTERS = (32, 33, 34, 35)
TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|"
    r"(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj))"
)

RANK16_R = 16
RANK16_ALPHA = 32
RANK16_TENSORS = 528
RANK16_PARAMS = 14_942_208
RANK16_ATTENTION = 120
RANK16_GATES = 144

# Certified v1 incumbent, starting AX SFT adapter, & parent benchmarks (3-seed H200 native HV judge).
INCUMBENT_DEV_AUROC = 0.625128
INCUMBENT_DEV_AUROC_BY_SEED = {42: 0.661482, 123: 0.614709, 2026: 0.599194}
# Starting AX rank-16 SFT adapter (`mission_ax.../hf/sft/sft.jsonl`, verified from disk):
AX_INIT_DEV_AUROC = 0.632054
AX_INIT_DEV_AUROC_BY_SEED = {42: 0.668447, 123: 0.624306, 2026: 0.603409}
PROMOTION_DEV_AUROC_FLOOR = max(INCUMBENT_DEV_AUROC, AX_INIT_DEV_AUROC)
PAIRED_CI_LO_FLOOR = -0.005
PARENT_RETENTION_MIN = 101
PARENT_RETENTION_TOTAL = 400
PARENT_RETENTION_BY_TASK = {
    "GSM8K": 15,
    "IFEval": 18,
    "MMLU-Pro": 66,
    "BFCL": 2,
}

# Stage A / Stage B exact IC2 constants.
STAGE_A_LR = 2.0e-5
STAGE_B_LR = 2.0e-6
STAGE_B_NLL_WEIGHT = 0.20
STAGE_B_KL_BETA = 0.15
ADAMW_BETAS = (0.9, 0.999)
ADAMW_EPS = 1.0e-8
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
TRAIN_SEED = 42

EXPECTED_SFT_ROWS = 6978
EXPECTED_SFT_CLINICAL = 5714
EXPECTED_SFT_BD_K3 = 864
EXPECTED_SFT_GSM8K = 400
EXPECTED_SFT_UPDATES = 384
EXPECTED_SFT_MICROBATCHES = 1314
EXPECTED_SFT_PADDED_TOKENS = 7_928_574
EXPECTED_DEV_ANTITHETIC_ROWS = 1763  # 808 * 2 (k=2) + 49 * 3 (k=3)

EXPECTED_RL_ROWS = 1332
EXPECTED_RL_UPDATES = 91
EXPECTED_RL_MICROBATCHES = 352
EXPECTED_RL_PADDED_TOKENS = 2_050_226


def need(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def digest(path: Path | str) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_bytes())


def dump_json(obj: Any) -> str:
    return json.dumps(
        obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_tokenizer(path: Path | str):
    from tokenizers import Tokenizer

    need(digest(path) == TOKENIZER_SHA, f"tokenizer digest mismatch: {path}")
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    need(
        tok.get_vocab_size() == 200058 and tok.token_to_id("<|endoftext|>") == EOS,
        "vocabulary mismatch",
    )
    return tok


def encode_ids(tok, text: str, limit: int = LIMIT) -> list[int]:
    result = tok.encode(text, add_special_tokens=False)
    need(not result.overflowing and 0 < len(result.ids) <= limit, "token overflow")
    return result.ids


def encode_with_eos(tok, messages: list[dict[str, str]], mask: list[int]) -> dict[str, Any]:
    """Render Inkling chat format and return EOS-inclusive half-open spans [lo, hi+1)."""
    roles = [m["role"] for m in messages]
    start = int(roles[0] == "system")
    n = len(messages) - start
    need(
        n >= 2
        and n % 2 == 0
        and roles[start::2][0] == "user"
        and all(x in ("user", "tool") for x in roles[start::2])
        and set(roles[start + 1 :: 2]) == {"assistant"}
        and n // 2 <= MAX_TURNS + 1,
        "turn order",
    )
    need(mask == [int(r == "assistant") for r in roles], "unsafe role mask")
    text, ranges = "", []
    for m in messages:
        raw = m["content"]
        need(raw.strip() and "<|" not in raw, "empty or special content")
        text += m["role"].capitalize() + "\n"
        if m["role"] == "assistant":
            ranges.append((len(text), len(text) + len(raw)))
            text += raw + "<|endoftext|>\n"
        else:
            text += raw + "\n\n"
    enc = tok.encode(text, add_special_tokens=False)
    seq = enc.ids
    need(not enc.overflowing and len(seq) <= LIMIT, "trajectory overflow")
    spans = []
    for a, b in ranges:
        i, j = enc.char_to_token(a), enc.char_to_token(b - 1) + 1
        need(
            i is not None
            and j is not None
            and i > 0
            and enc.token_to_chars(i)[0] == a
            and enc.token_to_chars(j - 1)[1] == b
            and j < len(seq)
            and seq[j] == EOS
            and tok.decode(seq[i:j], skip_special_tokens=False) == text[a:b],
            "assistant boundary or missing EOS",
        )
        # EOS-unmasked span: train through the first following <|endoftext|> (199999).
        spans.append([i, j + 1])
    return dict(ids=seq, spans=spans)


def positions(row: dict[str, Any]) -> list[int]:
    return [i for lo, hi in row["spans"] for i in range(lo, hi)]


def batches(rows: list[dict[str, Any]], key, width: int = 8, limit: int = 7800, sparse: bool = False):
    batch: list[dict[str, Any]] = []
    targets = 0
    for r in sorted(rows, key=key):
        size = key(r)
        count = sum(b - a for a, b in r["spans"]) if sparse else 0
        if batch and (
            len(batch) >= width
            or size * (len(batch) + 1) > limit
            or targets + count > 1536
        ):
            yield batch
            batch = []
            targets = 0
        need(0 < size <= LIMIT, "context bound")
        batch.append(r)
        targets += count
    if batch:
        yield batch


def sequence_batches(rows: list[dict[str, Any]], sparse: bool = False):
    return batches(
        rows,
        lambda t: len(t["ids"]),
        width=8,
        limit=7800 if sparse else 16384,
        sparse=sparse,
    )


def unique_inputs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return list({tuple(r["ids"]): r for r in rows}.values())


def updates(part: list[dict[str, Any]], stage: str):
    """Exact EY length-bucketed microbatch grouping with seed 42."""
    need(stage in ("sft", "rl"), f"unsupported stage: {stage}")
    rng = random.Random(TRAIN_SEED)
    if stage == "sft":
        units = list(sequence_batches(part, sparse=True))
        count = 16
    else:
        units = []
        for k in (2, 3):
            units.extend(
                batches(
                    [r for r in part if r["k"] == k],
                    lambda r: len(r["ids"]),
                    width=8,
                    limit=7800,
                    sparse=False,
                )
            )
        count = 12
    rng.shuffle(units)
    group: list[list[dict[str, Any]]] = []
    n = 0
    for unit in units:
        group.append(unit)
        n += len(unit)
        if n >= count:
            yield group
            group, n = [], 0
    if group:
        yield group


def pack_stats(part: list[dict[str, Any]], stage: str) -> dict[str, int]:
    groups = list(updates(part, stage))
    mbs = [b for g in groups for b in g]
    sizes = [(len(b), max(len(r["ids"]) for r in b)) for b in mbs]
    out = dict(
        updates=len(groups),
        microbatches=len(mbs),
        padded_tokens=sum(n * m for n, m in sizes),
        max_batch_tokens=max(n * m for n, m in sizes),
        rows=sum(n for n, _ in sizes),
    )
    if stage == "sft":
        out["max_logit_rows"] = max(sum(len(positions(r)) for r in b) for b in mbs)
    return out


def length_percentiles(lengths: list[int]) -> dict[str, int | float]:
    need(bool(lengths), "empty lengths")
    s = sorted(lengths)
    n = len(s)
    p50 = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0
    if float(p50).is_integer():
        p50 = int(p50)
    p95 = s[int(0.95 * (n - 1))]
    return dict(n=n, min=s[0], p50=p50, p95=p95, max=s[-1], total_tokens=sum(s))


def option_loss(logits, ref, y, beta: float = STAGE_B_KL_BETA, nll_weight: float = STAGE_B_NLL_WEIGHT):
    """Exact EY Stage-B loss: Brier + 0.20 * NLL + 0.15 * KL(current || frozen Stage-A ref)."""
    import torch.nn.functional as F

    k = logits.shape[-1]
    need(k in (2, 3) and ref.shape == logits.shape and beta > 0, "invalid option_loss anchor")
    logp = F.log_softmax(logits.float(), -1)
    p = logp.exp()
    kl = (p * (logp - ref.detach().float().log_softmax(-1))).sum(-1)
    brier = (p - F.one_hot(y, k)).square().sum(-1) / (2 if k == 2 else 1)
    nll = -logp.gather(1, y[:, None]).flatten()
    return brier + nll_weight * nll + beta * kl, kl


def family(cuda: bool):
    from halo.models.attention.inkling2_relative_flex import (
        register_inkling2_relative_flex,
    )
    from halo.models.families.inkling2 import apply_inkling2_patches

    apply_inkling2_patches()
    return (
        dict(text_config=register_inkling2_relative_flex(), vision_config="eager")
        if cuda
        else "eager"
    )


def load_release(path: Path | str, cuda: bool = False):
    import torch
    from halo.model_loading.finalization import finalize_loaded_model
    from transformers import AutoModelForImageTextToText

    m, info = AutoModelForImageTextToText.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=family(cuda),
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        need(
            not info.get(key),
            f"checkpoint incompatibility {key} {str(info.get(key))[:200]}",
        )
    if cuda:
        m = m.to("cuda")
    finalize_loaded_model(m)
    need(
        getattr(m.config, "quantization_config", None) is None,
        "packed config survived dequantization",
    )
    for layer in m.model.language_model.layers:
        for p in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            need(p.dtype == torch.bfloat16 and not p.is_meta, "unmaterialized expert")
    return m


def validate_rank16(model) -> dict[str, Any]:
    """Verify exact AX rank-16 trainable coverage: 528 FP32 tensors, 14,942,208 params."""
    import torch

    cfg = model.peft_config.get("default")
    need(cfg is not None, "missing default peft_config")
    need(
        cfg.r == RANK16_R
        and cfg.lora_alpha == RANK16_ALPHA
        and float(cfg.lora_dropout) == 0.0
        and cfg.bias == "none",
        f"unexpected LoRA config: r={cfg.r} alpha={cfg.lora_alpha} dropout={cfg.lora_dropout} bias={cfg.bias}",
    )
    modules = [
        n
        for n, m in model.named_modules()
        if hasattr(m, "lora_A") and "default" in m.lora_A
    ]
    ps = {k: p for k, p in model.named_parameters() if p.requires_grad}
    frozen_non_lora = [
        k for k, p in model.named_parameters() if (not p.requires_grad) and ("lora_" in k)
    ]
    need(not frozen_non_lora, f"frozen lora params detected: {len(frozen_non_lora)}")
    report = dict(
        r=cfg.r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=float(cfg.lora_dropout),
        bias=cfg.bias,
        tensors=len(ps),
        attention=sum(".self_attn." in n for n in modules),
        gates=sum("_message_gate." in n for n in modules),
        parameters=sum(p.numel() for p in ps.values()),
        dtypes=sorted({str(p.dtype) for p in ps.values()}),
    )
    need(
        len(ps) == RANK16_TENSORS
        and all("lora_" in n for n in ps)
        and all(p.dtype == torch.float32 for p in ps.values())
        and report["attention"] == RANK16_ATTENTION
        and report["gates"] == RANK16_GATES
        and report["parameters"] == RANK16_PARAMS,
        f"incorrect rank-16 adapter coverage: {report}",
    )
    return report


def weighted_auroc(
    y_bin: list[int], scores: list[float], weights: list[float] | None = None
) -> float:
    """Exact tied-rank Mann-Whitney AUROC matching clinical_metrics.weighted_auroc."""
    w = [1.0] * len(y_bin) if weights is None else list(weights)
    ties: dict[float, list[float]] = {}
    for s, y, wi in zip(scores, y_bin, w):
        bins = ties.setdefault(float(s), [0.0, 0.0])
        bins[int(y)] += float(wi)
    wins = pos = neg = 0.0
    for _, (n_w, p_w) in sorted(ties.items()):
        wins += p_w * (neg + 0.5 * n_w)
        neg += n_w
        pos += p_w
    return float(wins / (pos * neg)) if (pos > 0 and neg > 0) else float("nan")


def dev_s25_binary_auroc_by_seed(rows: list[dict[str, Any]]) -> dict[int, float]:
    """Compute exact per-seed trial-weighted binary AUROC on dev_s25 (808 endpoints, 227 trials)."""
    out: dict[int, float] = {}
    for seed in SEEDS:
        part = [
            r
            for r in rows
            if r["task"] == "dev_s25" and r["seed"] == seed and len(r["p"]) == 2
        ]
        need(len(part) == 808, f"expected 808 dev_s25 binary rows for seed {seed}, got {len(part)}")
        counts = collections.Counter(r["nct"] for r in part)
        need(len(counts) == 227, f"expected 227 dev_s25 trials for seed {seed}, got {len(counts)}")
        y_pos = [1 if int(r["y"]) == 0 else 0 for r in part]
        p_pos = [float(r["p"][0]) for r in part]
        w_tr = [1.0 / counts[r["nct"]] for r in part]
        out[seed] = round(weighted_auroc(y_pos, p_pos, w_tr), 6)
    return out


def _paired_trial_bootstrap(
    cand_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
    *,
    cand_by_seed: dict[int, float],
    ref_by_seed: dict[int, float],
    bootstrap_B: int = 2000,
    bootstrap_seed: int = 2026,
) -> dict[str, Any]:
    """Paired trial-clustered bootstrap keeping all 3 orderings per trial together."""
    cand_map = {
        (r["seed"], r["id"]): r
        for r in cand_rows
        if r["task"] == "dev_s25" and len(r["p"]) == 2
    }
    ref_map = {
        (r["seed"], r["id"]): r
        for r in ref_rows
        if r["task"] == "dev_s25" and len(r["p"]) == 2
    }
    need(set(cand_map.keys()) == set(ref_map.keys()) and len(cand_map) == 808 * 3, "paired dev_s25 key mismatch")

    by_trial: dict[str, list[tuple[int, int, float, float]]] = collections.defaultdict(list)
    for seed in SEEDS:
        ids_seed = sorted(k[1] for k in cand_map if k[0] == seed)
        for uid in ids_seed:
            rc = cand_map[(seed, uid)]
            rr = ref_map[(seed, uid)]
            need(rc["nct"] == rr["nct"] and rc["y"] == rr["y"], "paired row mismatch")
            by_trial[rc["nct"]].append(
                (seed, 1 if int(rc["y"]) == 0 else 0, float(rc["p"][0]), float(rr["p"][0]))
            )
    trials = sorted(by_trial.keys())
    need(len(trials) == 227, f"expected 227 paired trials, got {len(trials)}")

    trial_data = []
    for t in trials:
        per_seed = {s: [] for s in SEEDS}
        for s, yp, pc, pr in by_trial[t]:
            per_seed[s].append((yp, pc, pr))
        trial_data.append(per_seed)

    rng = random.Random(bootstrap_seed)
    diffs: list[float] = []
    n_trials = len(trial_data)
    for _ in range(bootstrap_B):
        chosen = [trial_data[rng.randrange(n_trials)] for _ in range(n_trials)]
        seed_diffs = []
        valid = True
        for s in SEEDS:
            ys: list[int] = []
            pcs: list[float] = []
            prs: list[float] = []
            ws: list[float] = []
            for td in chosen:
                items = td[s]
                w_item = 1.0 / len(items)
                for yp, pc, pr in items:
                    ys.append(yp)
                    pcs.append(pc)
                    prs.append(pr)
                    ws.append(w_item)
            ac = weighted_auroc(ys, pcs, ws)
            ar = weighted_auroc(ys, prs, ws)
            if math.isnan(ac) or math.isnan(ar):
                valid = False
                break
            seed_diffs.append(ac - ar)
        if valid:
            diffs.append(sum(seed_diffs) / len(SEEDS))
    diffs.sort()
    ci_lo = diffs[int(0.025 * len(diffs))] if diffs else float("nan")
    ci_hi = diffs[int(0.975 * len(diffs))] if diffs else float("nan")
    cand_mean = sum(cand_by_seed.values()) / len(SEEDS)
    ref_mean = sum(ref_by_seed.values()) / len(SEEDS)
    return {
        "bootstrap_B": bootstrap_B,
        "bootstrap_seed": bootstrap_seed,
        "trials": n_trials,
        "paired_delta": round(cand_mean - ref_mean, 6),
        "ci95_trial": [round(ci_lo, 6), round(ci_hi, 6)],
        "per_seed_delta": {str(s): round(cand_by_seed[s] - ref_by_seed[s], 6) for s in SEEDS},
    }


def paired_dev_s25_summary(
    cand_rows: list[dict[str, Any]],
    incumbent_rows: list[dict[str, Any]] | None = None,
    init_rows: list[dict[str, Any]] | None = None,
    *,
    bootstrap_B: int = 2000,
    bootstrap_seed: int = 2026,
    ci_lo_min: float = PAIRED_CI_LO_FLOOR,
) -> dict[str, Any]:
    """Compute 3-seed mean trial-weighted binary dev_s25 AUROC and paired trial-clustered CI.

    Strictly gates against max(v1_incumbent_dev_s25, starting_ax_adapter_dev_s25) AND requires
    the paired trial-clustered 95% CI lower bound to stay above `ci_lo_min` (default -0.005).
    """
    by_seed = dev_s25_binary_auroc_by_seed(cand_rows)
    mean_auroc = sum(by_seed.values()) / len(SEEDS)
    mean_auroc_r6 = round(mean_auroc, 6)

    inc_mean_r6 = INCUMBENT_DEV_AUROC
    init_mean_r6 = AX_INIT_DEV_AUROC
    res: dict[str, Any] = {
        "by_seed": {str(s): by_seed[s] for s in SEEDS},
        "mean_auroc_trial": mean_auroc_r6,
        "incumbent_mean_auroc_trial": INCUMBENT_DEV_AUROC,
        "init_adapter_mean_auroc_trial": AX_INIT_DEV_AUROC,
        "delta_vs_incumbent": round(mean_auroc_r6 - INCUMBENT_DEV_AUROC, 6),
        "ci_lo_floor": float(ci_lo_min),
    }

    ci_vs_inc_pass = True
    if incumbent_rows is not None:
        inc_by_seed = dev_s25_binary_auroc_by_seed(incumbent_rows)
        inc_mean_r6 = round(sum(inc_by_seed.values()) / len(SEEDS), 6)
        res["incumbent_recomputed_by_seed"] = {str(s): inc_by_seed[s] for s in SEEDS}
        res["incumbent_recomputed_mean"] = inc_mean_r6
        boot_inc = _paired_trial_bootstrap(
            cand_rows,
            incumbent_rows,
            cand_by_seed=by_seed,
            ref_by_seed=inc_by_seed,
            bootstrap_B=bootstrap_B,
            bootstrap_seed=bootstrap_seed,
        )
        res["paired_trial_bootstrap"] = boot_inc
        ci_lo_inc = boot_inc["ci95_trial"][0]
        ci_vs_inc_pass = (not math.isnan(ci_lo_inc)) and (ci_lo_inc > ci_lo_min)

    ci_vs_init_pass = True
    if init_rows is not None:
        init_by_seed = dev_s25_binary_auroc_by_seed(init_rows)
        init_mean_r6 = round(sum(init_by_seed.values()) / len(SEEDS), 6)
        res["init_adapter_recomputed_by_seed"] = {str(s): init_by_seed[s] for s in SEEDS}
        res["init_adapter_recomputed_mean"] = init_mean_r6
        boot_init = _paired_trial_bootstrap(
            cand_rows,
            init_rows,
            cand_by_seed=by_seed,
            ref_by_seed=init_by_seed,
            bootstrap_B=bootstrap_B,
            bootstrap_seed=bootstrap_seed,
        )
        res["paired_trial_bootstrap_vs_init"] = boot_init
        ci_lo_init = boot_init["ci95_trial"][0]
        ci_vs_init_pass = (not math.isnan(ci_lo_init)) and (ci_lo_init > ci_lo_min)

    effective_threshold = round(max(INCUMBENT_DEV_AUROC, AX_INIT_DEV_AUROC, inc_mean_r6, init_mean_r6), 6)
    auroc_beats_threshold = mean_auroc_r6 > effective_threshold
    paired_ci_gate_pass = bool(ci_vs_inc_pass and ci_vs_init_pass)

    res["effective_threshold_auroc"] = effective_threshold
    res["delta_vs_effective_threshold"] = round(mean_auroc_r6 - effective_threshold, 6)
    res["auroc_beats_threshold"] = auroc_beats_threshold
    res["paired_ci_vs_incumbent_pass"] = ci_vs_inc_pass
    res["paired_ci_vs_init_pass"] = ci_vs_init_pass
    res["paired_ci_gate_pass"] = paired_ci_gate_pass
    res["qualified"] = bool(auroc_beats_threshold and paired_ci_gate_pass)
    return res


def antithetic_dev_s25_average(view_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Average canonical probabilities across complete antithetic option-swap permutations on dev_s25.

    Expects:
      - k=2 endpoints (808): exact orders [[0, 1], [1, 0]] (1,616 views)
      - k=3 endpoints (49):  exact cyclic orders [[0, 1, 2], [1, 2, 0], [2, 0, 1]] (147 views)
    Returns (averaged_endpoint_rows, flip_and_metric_stats).
    """
    expected_orders = {
        2: {(0, 1), (1, 0)},
        3: {(0, 1, 2), (1, 2, 0), (2, 0, 1)},
    }
    grouped: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in view_rows:
        need(r.get("task") == "dev_s25", f"non-dev_s25 row in antithetic views: {r.get('task')}")
        grouped[r["id"]].append(r)

    need(len(grouped) == 857, f"expected 857 dev_s25 endpoints in antithetic views, got {len(grouped)}")
    averaged: list[dict[str, Any]] = []
    flips_by_k: dict[int, list[int]] = {2: [], 3: []}
    for uid in sorted(grouped.keys()):
        views = grouped[uid]
        k = len(views[0]["p"])
        need(k in (2, 3), f"bad k={k} on {uid}")
        got_orders = {tuple(v["order"]) for v in views}
        need(
            len(views) == k and got_orders == expected_orders[k],
            f"incomplete antithetic orders on {uid}: got {sorted(got_orders)}",
        )
        nct = views[0]["nct"]
        y = int(views[0]["y"])
        need(all(v["nct"] == nct and int(v["y"]) == y and len(v["p"]) == k for v in views), f"inconsistent views on {uid}")
        p_avg = [sum(float(v["p"][c]) for v in views) / k for c in range(k)]
        # Measure option-order flip rate across the k cyclic permutations.
        argmaxes = {int(max(range(k), key=lambda c: float(v["p"][c]))) for v in views}
        flips_by_k[k].append(1 if len(argmaxes) > 1 else 0)
        averaged.append(
            {
                "id": uid,
                "task": "dev_s25",
                "nct": nct,
                "y": y,
                "k": k,
                "p": p_avg,
                "order_flipped": len(argmaxes) > 1,
            }
        )

    bin_rows = [r for r in averaged if r["k"] == 2]
    tri_rows = [r for r in averaged if r["k"] == 3]
    need(len(bin_rows) == 808 and len(tri_rows) == 49, f"expected 808 k=2 + 49 k=3, got {len(bin_rows)}/{len(tri_rows)}")

    counts = collections.Counter(r["nct"] for r in bin_rows)
    need(len(counts) == 227, f"expected 227 binary dev_s25 trials, got {len(counts)}")
    y_pos = [1 if r["y"] == 0 else 0 for r in bin_rows]
    p_pos = [float(r["p"][0]) for r in bin_rows]
    w_tr = [1.0 / counts[r["nct"]] for r in bin_rows]
    auroc_tr = round(weighted_auroc(y_pos, p_pos, w_tr), 6)
    auroc_ep = round(weighted_auroc(y_pos, p_pos, None), 6)
    brier_ep = round(sum((p - y) ** 2 for p, y in zip(p_pos, y_pos)) / len(bin_rows), 6)
    acc_bin = round(sum(1 for r in bin_rows if int(max(range(2), key=lambda c: r["p"][c])) == r["y"]) / len(bin_rows), 6)
    acc_tri = round(sum(1 for r in tri_rows if int(max(range(3), key=lambda c: r["p"][c])) == r["y"]) / len(tri_rows), 6)

    stats = {
        "endpoints_total": len(averaged),
        "binary_endpoints": len(bin_rows),
        "three_option_endpoints": len(tri_rows),
        "binary_trials": len(counts),
        "antithetic_auroc_trial": auroc_tr,
        "antithetic_auroc_endpoint": auroc_ep,
        "antithetic_brier_endpoint": brier_ep,
        "antithetic_binary_accuracy": acc_bin,
        "antithetic_three_option_accuracy": acc_tri,
        "option_order_flip_rate_k2": round(sum(flips_by_k[2]) / len(flips_by_k[2]), 6),
        "option_order_flip_rate_k3": round(sum(flips_by_k[3]) / len(flips_by_k[3]), 6),
    }
    return averaged, stats


def antithetic_dev_s25_summary(
    cand_view_rows: list[dict[str, Any]],
    ref_view_rows: list[dict[str, Any]] | None = None,
    *,
    bootstrap_B: int = 2000,
    bootstrap_seed: int = 2026,
    ci_lo_min: float = PAIRED_CI_LO_FLOOR,
) -> dict[str, Any]:
    """Antithetic option-swap dev_s25 summary + paired trial-clustered bootstrap vs reference."""
    cand_avg, cand_stats = antithetic_dev_s25_average(cand_view_rows)
    res: dict[str, Any] = dict(cand_stats)
    if ref_view_rows is None:
        return res

    ref_avg, ref_stats = antithetic_dev_s25_average(ref_view_rows)
    res["ref_antithetic"] = ref_stats

    cand_bin = {r["id"]: r for r in cand_avg if r["k"] == 2}
    ref_bin = {r["id"]: r for r in ref_avg if r["k"] == 2}
    need(set(cand_bin.keys()) == set(ref_bin.keys()) and len(cand_bin) == 808, "paired antithetic key mismatch")

    by_trial: dict[str, list[tuple[int, float, float]]] = collections.defaultdict(list)
    for uid in sorted(cand_bin.keys()):
        rc, rr = cand_bin[uid], ref_bin[uid]
        need(rc["nct"] == rr["nct"] and rc["y"] == rr["y"], "paired antithetic row mismatch")
        by_trial[rc["nct"]].append((1 if rc["y"] == 0 else 0, float(rc["p"][0]), float(rr["p"][0])))
    trials = sorted(by_trial.keys())
    trial_data = [by_trial[t] for t in trials]
    rng = random.Random(bootstrap_seed)
    diffs: list[float] = []
    n_trials = len(trial_data)
    for _ in range(bootstrap_B):
        chosen = [trial_data[rng.randrange(n_trials)] for _ in range(n_trials)]
        ys: list[int] = []
        pcs: list[float] = []
        prs: list[float] = []
        ws: list[float] = []
        for items in chosen:
            w_item = 1.0 / len(items)
            for yp, pc, pr in items:
                ys.append(yp)
                pcs.append(pc)
                prs.append(pr)
                ws.append(w_item)
        ac = weighted_auroc(ys, pcs, ws)
        ar = weighted_auroc(ys, prs, ws)
        if not (math.isnan(ac) or math.isnan(ar)):
            diffs.append(ac - ar)
    diffs.sort()
    ci_lo = diffs[int(0.025 * len(diffs))] if diffs else float("nan")
    ci_hi = diffs[int(0.975 * len(diffs))] if diffs else float("nan")
    delta = round(cand_stats["antithetic_auroc_trial"] - ref_stats["antithetic_auroc_trial"], 6)
    res["paired_vs_ref"] = {
        "bootstrap_B": bootstrap_B,
        "bootstrap_seed": bootstrap_seed,
        "trials": n_trials,
        "paired_delta": delta,
        "ci95_trial": [round(ci_lo, 6), round(ci_hi, 6)],
        "flip_rate_k2_delta": round(cand_stats["option_order_flip_rate_k2"] - ref_stats["option_order_flip_rate_k2"], 6),
        "beats_ref": bool(cand_stats["antithetic_auroc_trial"] > ref_stats["antithetic_auroc_trial"]),
        "ci_pass": bool((not math.isnan(ci_lo)) and (ci_lo > ci_lo_min)),
    }
    return res
