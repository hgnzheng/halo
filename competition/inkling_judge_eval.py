"""Native, offline ft-inkling judge and CPU replay of saved clinical forecasts."""

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import score_retention_400 as retention
from clinical_metrics import score_predictions
from score_retention_400 import decode, require

ROOT = Path(__file__).resolve().parent
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "thinkingmachines/Inkling-2-Mini-Base"
REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
FOLDS_SHA = "93d2ef1ff2391b4a887ce761fa2a4f8ee07d5ecf8a8ad406a11a9e75377332b0"
SEEDS = (42, 123, 2026)
DEV = "dev_s25"
SUMMER = "test_s26"
EXCLUDED = "test_s26_NCT05620641_124"
LIMIT = 12288
EOS, PAD = 199999, 199998
PACKED = ROOT / "clinical_inputs.jsonl.gz"
INPUT_SHA = "8809854408e0cf0f6231dd54a4119416b3ece120ba038a86dad3cb215e4e7957"
CAPS = {"GSM8K": 512, "IFEval": 2048, "BFCL": 512, "MMLU-Pro": 1}


def dump(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    )


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        return [decode(line) for line in f]


def folds():
    path = ROOT / "dev_folds.json"
    require(digest(path) == FOLDS_SHA, "development fold map changed")
    return decode(path.read_bytes())


def roster(rows, seeds):
    """Check the full trial and label roster independently for each seed."""
    groups = defaultdict(dict)
    for r in rows:
        seed, uid, k = r["seed"], r["id"], len(r["p"])
        require(
            seed in seeds and uid not in groups[seed],
            "extra seed or duplicate endpoint",
        )
        require(
            k in (2, 3) and type(r["y"]) is int and r["y"] in range(k), "invalid class"
        )
        p = r["p"]
        require(
            all(type(v) in (float, int) and 0 <= v <= 1 for v in p)
            and abs(sum(p) - 1) < 2e-7,
            "invalid probability",
        )
        groups[seed][uid] = (r["task"], r["nct"], r["y"], k)
    expected = groups[seeds[0]]
    require(all(groups[s] == expected for s in seeds), "unmatched seeds")
    validate_roster(expected)
    return expected


def validate_roster(expected):
    require(
        all(type(y) is int and y in range(k) for task, n, y, k in expected.values()),
        "invalid class",
    )
    counts = Counter((task, k) for task, n, y, k in expected.values())
    target = {
        (DEV, 2): 808,
        (DEV, 3): 49,
        (SUMMER, 2): 268 + int(EXCLUDED in expected),
        (SUMMER, 3): 35,
        ("test_fall26", 2): 436,
        ("live_2026_34", 2): 34,
    }
    require(counts == target, "incomplete clinical roster")
    dev = folds()
    require(
        {n for task, n, y, k in expected.values() if task == DEV} == dev.keys(),
        "development trial mismatch",
    )
    require(
        not any(task != DEV and n in dev for task, n, y, k in expected.values()),
        "trial leakage",
    )


def summarize(predictions):
    """Keep input order for tie-sensitive average precision and trial resampling."""
    groups = defaultdict(list)
    for r in predictions:
        k = len(r["p"])
        groups[r["task"], k, r["seed"]].append(r)
        if r["task"] == SUMMER and r["id"] != EXCLUDED:
            groups["summer303", k, r["seed"]].append(r)
    by_task = defaultdict(dict)
    for (task, k, seed), group in groups.items():
        scores = score_predictions(group, k, bootstrap_B=200, seed=seed)
        by_task[f"{task}/{k}"][str(seed)] = {
            name: v if not isinstance(v, float) or math.isfinite(v) else None
            for name, v in scores.items()
        }
    result = {}
    for task, scores in by_task.items():
        aggregate = {}
        for field in (
            "brier_endpoint",
            "logloss_endpoint",
            "accuracy",
            "macro_f1",
            "auroc_trial",
        ):
            vals = [m[field] for m in scores.values()]
            if None not in vals:
                aggregate[field] = {
                    "mean": statistics.mean(vals),
                    "sample_variance": statistics.variance(vals)
                    if len(vals) > 1
                    else None,
                }
        result[task] = {"by_seed": scores, "aggregate": aggregate}
    return result


def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(rows):
    """Minimize trial-weighted development log loss, with zero class offsets."""
    require(rows and all(r["task"] == DEV for r in rows), "development only")
    require(
        len({(r["seed"], len(r["p"])) for r in rows}) == 1
        and len({r["id"] for r in rows}) == len(rows),
        "mixed or repeated fit",
    )
    p = np.asarray([r["p"] for r in rows], dtype=float)
    require(
        np.all(p > 0) and np.allclose(p.sum(1), 1, rtol=0, atol=2e-7),
        "invalid fit probabilities",
    )
    # The source stores float32 softmax outputs. Preserve them for raw metrics.
    z = np.log(p / p.sum(axis=1, keepdims=True))
    if np.all(np.ptp(z, axis=1) == 0):
        return 1.0
    counts = Counter(r["nct"] for r in rows)
    w = np.array([1 / counts[r["nct"]] for r in rows]) / len(counts)
    target = z[np.arange(len(p)), [r["y"] for r in rows]]
    lo, hi = 0.05, 4.0
    for _ in range(60):
        a = (lo + hi) / 2
        if w @ ((softmax(a * z) * z).sum(1) - target) > 0:
            hi = a
        else:
            lo = a
    return 2 / (lo + hi)


def temperature_only(p, T):
    p = np.asarray(p, dtype=float)
    require(
        math.isfinite(T)
        and T > 0
        and p.ndim == 1
        and len(p) in (2, 3)
        and np.all(p >= 0)
        and abs(p.sum() - 1) < 2e-7,
        "invalid temperature or probabilities",
    )
    with np.errstate(divide="ignore"):
        q = softmax(np.log(p / p.sum()) / T)
    require(q.argmax() == p.argmax(), "decision changed")
    return q.tolist()


def calibrate(rows):
    fold = folds()
    dev = defaultdict(list)
    for r in rows:
        if r["task"] == DEV:
            dev[r["seed"], len(r["p"])].append(r)
        else:
            require(r["nct"] not in fold, "trial leakage")
    fits = defaultdict(dict)
    for (seed, k), train in dev.items():
        require({fold[r["nct"]] for r in train} == set(range(5)), "incomplete folds")
        held = {
            str(i): fit_temperature([r for r in train if fold[r["nct"]] != i])
            for i in range(5)
        }
        fits[str(seed)][str(k)] = {
            "T": fit_temperature(train),
            "b": 0,
            "fit_split": DEV,
            "n": len(train),
            "by_excluded_fold": held,
        }
    out = []
    for r in rows:
        fit = fits[str(r["seed"])][str(len(r["p"]))]
        T = (
            fit["by_excluded_fold"][str(fold[r["nct"]])]
            if r["task"] == DEV
            else fit["T"]
        )
        out.append(dict(r, p=temperature_only(r["p"], T)))
    return out, dict(fits)


def clinical_data(path):
    """Accept canonical head/options JSONL or the 303-summer judge schema."""
    if path.is_dir():
        files = [
            path / f
            for f in (
                "clinical_inputs.jsonl.gz",
                "clinical.jsonl.gz",
                "clinical.jsonl",
                "evaluation.jsonl",
            )
            if (path / f).is_file()
        ]
        require(len(files) == 1, "specify one clinical file")
        path = files[0]
    data = []
    fold = folds()
    rows = records(path)
    if rows and "ids" in rows[0]:
        require(
            lengths(rows)["sha256"] == INPUT_SHA, "different packed clinical inputs"
        )
        return rows
    for r in rows:
        task = r.get("task", r.get("split"))
        if task == "test_s26_303":
            require(r["id"] != EXCLUDED, "excluded endpoint in summer303")
            task = SUMMER
        nct = r.get("nct", r.get("nct_id"))
        group = r.get("group", nct)
        options = r["options"]
        head = r.get("head", r.get("prompt"))
        require(
            nct and head and len(options) in (2, 3) and all(o.strip() for o in options),
            "invalid clinical data",
        )
        require(
            (group in fold) == (task == DEV)
            and (
                task != DEV
                or (group == nct and r.get("fold", fold[group]) == fold[group])
            ),
            "fold or alias mismatch",
        )
        data.append(
            {
                "id": r["id"],
                "nct": nct,
                "task": task,
                "y": r.get("y", r.get("answer_index")),
                "head": head,
                "options": options,
            }
        )
    return data


def clinical_prompt(r, seed):
    order = list(range(len(r["options"])))
    random.Random(str(seed) + r["id"]).shuffle(order)
    options = "\n".join(
        f"{chr(65 + j)}) {r['options'][i]}" for j, i in enumerate(order)
    )
    text = r["head"].rstrip() + "\n" + options + "\n\nMost likely option\n"
    require(
        not re.search(
            r"(?i)nct[ #:_.-]*\d{8}|ground_truth|answer_index|observed outcome:", text
        ),
        "unblinded prompt",
    )
    return text, order


def general_prompt(r):
    task = r["task"]
    q = r["prompt"]
    if task == "MMLU-Pro":
        options = "\n".join(
            c + ") " + s for c, s in zip(retention.LETTERS, r["options"], strict=True)
        )
        return "Question\n" + q + "\n" + options + "\n\nMost likely option\n"
    if task == "GSM8K":
        q += "\nFinish with #### followed by the numeric answer alone."
    if task == "BFCL":
        q = (
            "Available functions\n"
            + dump(r["function"])
            + "\n"
            + q
            + '\nReturn only a JSON array of calls. Each object must have a "name" and an "arguments" object. Use the exact function names and parameter types.'
        )
    return "User\n" + q + "\n\nAssistant\n"


def resolve_base(value):
    if Path(value).is_dir():
        return Path(value)
    require(value == MODEL, "stage a local Mini Base snapshot")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(MODEL, revision=REVISION, local_files_only=True, token=False)
    )


def tokenizer(base):
    from tokenizers import Tokenizer

    config = decode((base / "config.json").read_bytes())
    require(
        config["architectures"] == ["Inkling2LoopForConditionalGeneration"]
        and config["eos_token_id"] == EOS
        and config["text_config"]["loop_config"]["num_passes"] == 3,
        "expected Mini Base with three passes",
    )
    path = base / "tokenizer.json"
    require(digest(path) == TOKENIZER_SHA, "different tokenizer")
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    require(
        tok.get_vocab_size() == 200058 and tok.token_to_id("<|endoftext|>") == EOS,
        "vocabulary mismatch",
    )
    return tok


def tokens(tok, text):
    enc = tok.encode(text, add_special_tokens=False)
    require(not enc.overflowing and 0 < len(enc.ids) <= LIMIT, "prompt overflow")
    return enc.ids


def prepare(tok, data, seeds, panel):
    clinical = []
    letters = []
    for c in retention.LETTERS:
        (i,) = tokens(tok, c)
        letters.append(i)
    if data and "ids" in data[0]:
        clinical = [r for r in data if r["seed"] in seeds]
    else:
        clinical = encode_clinical(tok, data, seeds)
    general = []
    for r in panel:
        ids = tokens(tok, general_prompt(r))
        require(len(ids) + CAPS[r["task"]] <= LIMIT, "retention context overflow")
        general.append({"id": r["id"], "task": r["task"], "ids": ids})
    return clinical, general, letters


def encode_clinical(tok, data, seeds):
    clinical = []
    for r in data:
        for seed in seeds:
            prompt, order = clinical_prompt(r, seed)
            clinical.append(
                {
                    "id": r["id"],
                    "task": r["task"],
                    "nct": r["nct"],
                    "y": r["y"],
                    "seed": seed,
                    "ids": tokens(tok, prompt),
                    "order": order,
                }
            )
    return clinical


def clinical_roster(data):
    result = {}
    for r in data:
        if "seed" in r and r["seed"] != SEEDS[0]:
            continue
        require(r["id"] not in result, "duplicate clinical id")
        k = len(r["order"] if "order" in r else r["options"])
        result[r["id"]] = (r["task"], r["nct"], r["y"], k)
    validate_roster(result)
    return result


def load_release(base, device):
    import torch
    from halo.model_loading.finalization import finalize_loaded_model
    from halo.models.families.inkling2 import apply_inkling2_patches
    from transformers import AutoModelForImageTextToText

    apply_inkling2_patches()
    attention = "eager"
    if device == "cuda":
        from halo.models.attention.inkling2_relative_flex import (
            register_inkling2_relative_flex,
        )

        attention = {
            "text_config": register_inkling2_relative_flex(),
            "vision_config": "eager",
        }
    model, info = AutoModelForImageTextToText.from_pretrained(
        base,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=attention,
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        require(not info.get(key), "checkpoint incompatibility " + key)
    model = model.to(device)
    finalize_loaded_model(model)
    require(
        getattr(model.config, "quantization_config", None) is None,
        "quantized checkpoint did not unpack",
    )
    require(
        model.config.text_config.loop_num_passes == 3, "loop configuration mismatch"
    )
    for layer in model.model.language_model.layers:
        for p in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            require(
                p.dtype == torch.bfloat16 and not p.is_meta, "unmaterialized expert"
            )
    return model.eval()


def attach_adapter(model, path):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open

    config = decode((path / "adapter_config.json").read_bytes())
    require(
        config.get("base_model_name_or_path") == MODEL
        and config.get("revision") in (None, REVISION)
        and config["peft_type"] == "LORA"
        and (path / "adapter_model.safetensors").is_file(),
        "adapter identity",
    )
    adapted = PeftModel.from_pretrained(
        model, str(path), local_files_only=True, is_trainable=False
    ).eval()
    live = get_peft_model_state_dict(adapted, save_embedding_layers=False)
    with safe_open(
        path / "adapter_model.safetensors", framework="pt", device="cpu"
    ) as saved:
        require(live and set(saved.keys()) == set(live), "incomplete adapter keys")
        for name, weight in live.items():
            original = saved.get_tensor(name)
            require(
                torch.equal(weight.detach().cpu().to(original.dtype), original),
                "adapter weight mismatch",
            )
    return adapted


def last(model, seqs, letters):
    """Right padding and selected real positions reproduce the original forward pass."""
    import torch

    device = next(model.parameters()).device
    width = max(map(len, seqs))
    x = torch.tensor([s + [0] * (width - len(s)) for s in seqs], device=device)
    cols = torch.tensor([len(s) - 1 for s in seqs], device=device)
    keep, inv = cols.unique(return_inverse=True)
    logits = model(input_ids=x, logits_to_keep=keep, use_cache=False).logits
    z = logits[torch.arange(len(seqs), device=device), inv].float()[:, letters].cpu()
    require(torch.isfinite(z).all().item(), "non-finite logits")
    return z


def batches(rows, n):
    rows = sorted(rows, key=lambda r: len(r["ids"]))
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


def predict(model, clinical, letters, batch_size):
    out = []
    for batch in batches(clinical, batch_size):
        logits = last(model, [r["ids"] for r in batch], letters)
        for z, r in zip(logits, batch, strict=True):
            order = r["order"]
            q = z[: len(order)].softmax(-1).tolist()
            p = [q[order.index(i)] for i in range(len(order))]
            out.append(
                {
                    "id": r["id"],
                    "seed": r["seed"],
                    "task": r["task"],
                    "nct": r["nct"],
                    "y": r["y"],
                    "p": p,
                }
            )
    return out


def generate(model, seqs, cap, pad=PAD, eos=EOS):
    """Greedy left-padded decoding. Report every sequence that reaches the budget."""
    import torch

    device = next(model.parameters()).device
    width = max(map(len, seqs))
    x = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device=device)
    mask = torch.tensor(
        [[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device
    )
    y = model.generate(
        input_ids=x,
        attention_mask=mask,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad,
        eos_token_id=eos,
        max_new_tokens=cap,
    )
    for seq in y[:, width:].tolist():
        if eos in seq:
            yield seq[: seq.index(eos)], False
        else:
            yield seq, True


def _generate_batch(model, ids, cap, progress):
    """Retry smaller batches on CUDA OOM without committing partial answers."""
    import torch

    try:
        return list(generate(model, ids, cap))
    except torch.cuda.OutOfMemoryError:
        if len(ids) == 1:
            raise
    # Leave the exception scope first so the failed forward releases its cache.
    torch.cuda.empty_cache()
    mid = len(ids) // 2
    if progress:
        progress(f"CUDA OOM splitting {len(ids)} rows into {mid} + {len(ids) - mid}")
    return _generate_batch(model, ids[:mid], cap, progress) + _generate_batch(
        model, ids[mid:], cap, progress
    )


def predict_general(model, tok, rows, letters, batch_size, *, progress=None):
    out = []
    vocab_size = tok.get_vocab_size()
    for task, cap in CAPS.items():
        group = [r for r in rows if r["task"] == task]
        size = batch_size[task] if isinstance(batch_size, dict) else batch_size
        start = time.monotonic()
        done = tokens_out = capped = 0
        if progress:
            progress(f"{task} start rows={len(group)} batch={size} cap={cap}")
        for batch in batches(group, size):
            t = time.monotonic()
            ids = [r["ids"] for r in batch]
            if task == "MMLU-Pro":
                answers = last(model, ids, letters).argmax(-1).tolist()
                generated = [([letters[i]], False) for i in answers]
            else:
                generated = _generate_batch(model, ids, cap, progress)
            for r, (seq, hit) in zip(batch, generated, strict=True):
                require(
                    all(0 <= i < vocab_size for i in seq),
                    "invalid generated token",
                )
                tokens_out += len(seq)
                capped += hit
                out.append(
                    {
                        "id": r["id"],
                        "response": tok.decode(seq, skip_special_tokens=False),
                        "generated_tokens": len(seq),
                        "hit_limit": hit,
                    }
                )
            done += len(batch)
            if progress:
                progress(
                    f"{task} rows={done}/{len(group)} tokens={tokens_out} capped={capped} "
                    f"batch_seconds={time.monotonic() - t:.2f} seconds={time.monotonic() - start:.2f}"
                )
    return out


def lengths(part):
    lens = [len(r["ids"]) for r in part]
    return {
        "n": len(lens),
        "tokens": sum(lens),
        "p50": float(np.percentile(lens, 50)),
        "p95": float(np.percentile(lens, 95)),
        "maximum": max(lens),
        "truncated": 0,
        "sha256": hashlib.sha256(
            "".join(dump(r) + "\n" for r in part).encode()
        ).hexdigest(),
    }


def outputs(folder, name, rows):
    path = folder / name
    with path.open("x", encoding="utf-8") as f:
        for r in rows:
            f.write(dump(r) + "\n")
    return digest(path)


def run(a):
    start = time.monotonic()
    seeds = SEEDS if a.seed is None else (a.seed,)
    data = clinical_data(a.dataset or PACKED)
    expected_roster = clinical_roster(data)
    panel = retention.load_panel(a.retention_panel)
    report = {
        "seeds": seeds,
        "calibration_mode": a.calibration_mode,
        "retention_panel_sha256": retention.PANEL_SHA,
        "folds_sha256": FOLDS_SHA,
    }
    if a.replay:
        require(
            not (a.preflight or a.adapter),
            "cannot load an adapter or preflight in replay mode",
        )
        raw = records(a.replay)
        require(all(r["seed"] in SEEDS for r in raw), "unknown replay seed")
        rows = [r for r in raw if r["seed"] in seeds]
        report.update(mode="clinical_replay", predictions_sha256=digest(a.replay))

    else:
        require(data and not a.receipt, "native evaluation needs a clinical dataset")
        base = resolve_base(a.base_model)
        tok = tokenizer(base)
        clinical, general, letters = prepare(tok, data, seeds, panel)
        report.update(
            mode="preflight" if a.preflight else "native",
            image=IMAGE,
            base_config_sha256=digest(base / "config.json"),
            device=a.device,
            model=MODEL,
            expected_revision=REVISION,
            tokenizer_sha256=TOKENIZER_SHA,
            letters=letters,
            clinical_inputs=lengths(clinical),
            retention_inputs=lengths(general),
            batch_size=a.batch_size,
            role="adapter" if a.adapter else "base",
            max_new_tokens=CAPS,
        )
        if a.preflight:
            return report
        import torch

        torch.manual_seed(42)
        model = load_release(base, a.device)
        if a.adapter:
            model = attach_adapter(model, a.adapter)
            report["adapter_sha256"] = digest(a.adapter / "adapter_model.safetensors")
            report["adapter_config_sha256"] = digest(a.adapter / "adapter_config.json")
        with torch.no_grad():
            rows = predict(model, clinical, letters, a.batch_size)
            answers = predict_general(model, tok, general, letters, a.batch_size)
        report["retention"] = retention.score(panel, answers)
        by_id = {r["id"]: r["task"] for r in panel}
        capped = Counter(by_id[p["id"]] for p in answers if p["hit_limit"])
        report["retention"]["at_generation_limit"] = {
            task: capped[task] for task in CAPS
        }
        report["retention"]["scope"] = "one deterministic pass per checkpoint"
    require(roster(rows, seeds) == expected_roster, "dataset mismatch")
    scores = summarize(rows)
    report.update(
        n=len(rows),
        scores={"clinical": scores},
        summer_endpoints=303 + int(EXCLUDED in expected_roster),
    )
    if EXCLUDED not in expected_roster:
        for key in ("test_s26/2", "test_s26/3"):
            scores.pop(key)

    if a.receipt:
        expected = decode(a.receipt.read_bytes())["scores"]["clinical"]
        if len(seeds) == 1:
            expected = {k: v["by_seed"][str(a.seed)] for k, v in expected.items()}
            actual = {k: v["by_seed"][str(a.seed)] for k, v in scores.items()}
        else:
            actual = scores
        require(actual == expected, "clinical receipt mismatch")
        report.update(receipt_match=True, receipt_sha256=digest(a.receipt))
    if a.calibration_mode == "temp-only":
        calibrated, fits = calibrate(rows)
        cal_scores = summarize(calibrated)
        report.update(
            calibrated={"clinical": {k: cal_scores[k] for k in scores}, "fits": fits}
        )
    if a.out is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        files = {"raw.jsonl": outputs(a.out, "raw.jsonl", rows)}
        if not a.replay:
            files["retention.jsonl"] = outputs(a.out, "retention.jsonl", answers)
        if a.calibration_mode == "temp-only":
            files["calibrated.jsonl"] = outputs(a.out, "calibrated.jsonl", calibrated)
        report["files"] = files
    report["elapsed_s"] = round(time.monotonic() - start, 3)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        default=MODEL,
        help="staged local directory or cached pinned model ID",
    )
    parser.add_argument(
        "--adapter", type=Path, help="local LoRA directory. Omit for base"
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="clinical JSONL or JSONL.gz, defaults to frozen tokenized inputs",
    )
    parser.add_argument("--retention-panel", type=Path, default=retention.PANEL)
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="default runs all three permutations"
    )
    parser.add_argument(
        "--calibration-mode", choices=("raw", "temp-only"), default="temp-only"
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") != "" else "cpu",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--replay",
        type=Path,
        nargs="?",
        const=ROOT / "replay" / "base.jsonl.gz",
        help="score saved clinical probabilities on CPU",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        help="verify every raw clinical metric against this receipt",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="verify tokenization without loading weights",
    )
    parser.add_argument(
        "--out", type=Path, help="new output directory or omit for JSON on stdout"
    )
    a = parser.parse_args()
    require(a.batch_size > 0, "invalid batch size")
    if a.out:
        require(
            not a.out.exists() or not any(a.out.iterdir()),
            "use an empty output directory",
        )
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    result = run(a)
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        with (a.out / "receipt.json").open("x", encoding="utf-8") as f:
            f.write(dump(result) + "\n")
    print(dump(result))


if __name__ == "__main__":
    main()
