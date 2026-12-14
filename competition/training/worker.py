"""One bounded remote process. No remote service is used for rewards or inference."""

import json
import math
import os
import random
import shutil
import statistics
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from inkling_core import (
    EOS,
    LIMIT,
    MODEL,
    REVISION,
    SEEDS,
    STAGES,
    adapter,
    choices,
    dapo,
    digest,
    dump,
    need,
    positions,
    proper_score,
    read,
    tokenizer,
    validate,
)
from metrics import score_predictions

START = time.monotonic()
EXCHANGE = Path(os.environ.get("TRAINING_EXCHANGE_DIR", "/exchange"))
BASE_DIR = Path(os.environ.get("TRAINING_BASE_DIR", "/base"))
DRAW_COUNT = 3


def load(key):
    with Path(key + ".jsonl").open() as f:
        return [json.loads(line) for line in f]


def batches(rows, n):
    for i in range(0, len(rows), n):
        yield rows[i : i + n]


def sparse(model, seq, indices):
    device = next(model.parameters()).device
    need(0 < len(seq) <= LIMIT and min(indices) > 0 and max(indices) < len(seq), "invalid sparse target")
    x = torch.tensor(seq, device=device)
    ix = torch.tensor(indices, device=device)
    logits = model(input_ids=x[None, :-1], use_cache=False, logits_to_keep=ix - 1).logits[0].float()
    return logits, x[ix]


def logps(model, row):
    pos = positions(row)
    logits, labels = sparse(model, row["ids"], pos)
    if "allowed" not in row:
        return -F.cross_entropy(logits, labels, reduction="none")
    # Exactly the constrained categorical distributions used to sample these actions.
    return torch.stack(
        [
            logits[i, legal].log_softmax(-1)[legal.index(row["ids"][pos[i]])]
            for i, legal in enumerate(row["allowed"])
        ]
    )


@torch.no_grad()
def last(model, seqs):
    """Causal right padding. Only each row's final real position is scored."""
    dev = next(model.parameters()).device
    end = [len(s) - 1 for s in seqs]
    need(min(end) >= 0 and max(end) < LIMIT, "prompt overflow")
    x = torch.tensor([s + [0] * (max(end) + 1 - len(s)) for s in seqs], device=dev)
    col = torch.tensor(end, device=dev)
    keep, inv = col.unique(return_inverse=True)
    out = model(input_ids=x, logits_to_keep=keep, use_cache=False).logits
    return out[torch.arange(len(seqs), device=dev), inv].float()


def rollout(model, task, draws=DRAW_COUNT):
    """Sample fresh trajectories in the finite menu of dated Rewind actions."""
    paths = [
        dict(ids=task["prefix"].copy(), spans=[], allowed=[], old=[], seen=set(), final=False)
        for _ in range(draws)
    ]
    pending = paths.copy()
    model.eval()
    while pending:
        legal = []
        for p in pending:
            actions = choices(task, p["seen"])
            if not actions and not p["final"]:
                p["final"] = True
                p["ids"].extend(task["grid"])
            allowed = task["digits"] if p["final"] else [task["codes"][j] for j in actions]
            legal.append(allowed)
        z = last(model, [p["ids"] for p in pending])
        again = []
        for logits, p, allowed in zip(z, pending, legal, strict=True):
            lp = logits[allowed].log_softmax(-1)
            i = int(torch.multinomial(lp.exp(), 1))
            start = len(p["ids"])
            p["spans"].append([start, start + 1])
            p["ids"].append(allowed[i])
            p["allowed"].append(allowed)
            p["old"].append(lp[i].item())
            if p["final"]:
                prob = (i + 0.5) / 10
                p["reward"] = proper_score([prob, 1 - prob], task["y"])
                need(len(p["ids"]) <= task["bound"] and len(p["old"]) <= 10, "rollout bound")
                p["old"] = torch.tensor(p["old"])
                continue
            action = task["codes"].index(allowed[i])
            if action == len(task["observations"]):
                p["final"] = True
                p["ids"].extend(task["grid"])
            else:
                p["seen"].add(action)
                p["ids"].extend(task["observations"][action])
            again.append(p)
        pending = again
    return dict(paths=paths, rewards=[p["reward"] for p in paths])


def optimizer(model, lr):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)


def step(model, opt, examples):
    total = sum(len(positions(row)) for row, _ in examples)
    need(total > 0, "empty update")
    opt.zero_grad(set_to_none=True)
    model.train()
    loss = 0.0
    for row, adv in examples:
        now = logps(model, row)
        terms = -row["weight"] * now if adv is None else dapo(now, row["old"].to(now.device), adv)
        objective = terms.sum() / total
        objective.backward()
        loss += objective.detach().item()
    torch.nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], 1.0, error_if_nonfinite=True)
    opt.step()
    return loss


def contrast_batch(batch):
    examples = []
    for g in batch:
        r = g["rewards"]
        sigma = statistics.pstdev(r)
        if sigma < 1e-10:
            continue
        for p, v in zip(g["paths"], r, strict=True):
            examples.append((p, (v - statistics.mean(r)) / sigma))
    return examples


def train(model, stage, data):
    random.Random(42).shuffle(data)
    opt = optimizer(model, dict(sft=1e-4, offline=1e-5, online=5e-6)[stage])
    if stage == "offline":
        # No teacher propensities exist. Score both draws with the same frozen
        # SFT snapshot before any offline update. This is a reference ratio.
        model.eval()
        with torch.no_grad():
            for g in data:
                for p in g["paths"]:
                    p["old"] = logps(model, p).cpu()
    losses = []
    skipped = turns = 0
    for batch in batches(data, 8 if stage == "sft" else 4):
        if stage == "sft":
            examples = [(r, None) for r in batch]
        else:
            if stage == "online":
                batch = [rollout(model, r) for r in batch]
                turns += sum(len(p["spans"]) for g in batch for p in g["paths"])
            examples = contrast_batch(batch)
            skipped += len(batch) - len(examples) // len(batch[0]["paths"])
        if examples:
            # Two optimizer passes over each on-policy batch retain the original
            # sampling log probabilities through the second, clipped update.
            for _ in range(2 if stage == "online" else 1):
                losses.append(step(model, opt, examples))
            if len(losses) % 25 == 0:
                print(
                    dump(dict(stage=stage, steps=len(losses), seconds=round(time.monotonic() - START))),
                    flush=True,
                )
    need(losses and all(map(math.isfinite, losses)), "no finite updates")
    opt.zero_grad(set_to_none=True)
    model.eval()
    return dict(
        stage=stage,
        examples=len(data),
        steps=len(losses),
        mean_loss=statistics.mean(losses),
        equal_reward_groups=skipped,
        agent_decisions=turns,
    )


def checkpoint(model, name):
    dest = Path(name)
    active = model.active_adapter
    model.save_pretrained(dest, selected_adapters=[active], save_embedding_layers=False)
    folder = dest if active == "default" else dest / active
    cfg = folder / "adapter_config.json"
    config = read(cfg)
    config.update(base_model_name_or_path=MODEL, revision=REVISION)
    cfg.write_text(dump(config))
    weights = folder / "adapter_model.safetensors"
    return folder, [weights, cfg]


def soup(model, first):
    # Concatenating factors gives exactly half of each update, with no A/B cross terms.
    model.load_adapter(str(first), adapter_name="early", is_trainable=False)
    model.add_weighted_adapter(["early", "default"], [0.5, 0.5], "blend", combination_type="cat")
    # PEFT may create new factors in the base bfloat16 dtype. Form the
    # concatenation in float32 so a small early contribution survives rounding.
    with torch.no_grad():
        for layer in list(model.modules()):
            if hasattr(layer, "lora_A") and "blend" in layer.lora_A:
                sources = ("early", "default")
                a = torch.cat([layer.lora_A[k].weight.float() for k in sources])
                b = torch.cat(
                    [
                        layer.lora_B[k].weight.float() * (0.5 * layer.scaling[k] / layer.scaling["blend"])
                        for k in sources
                    ],
                    dim=1,
                )
                layer.lora_A["blend"].float().weight.copy_(a)
                layer.lora_B["blend"].float().weight.copy_(b)
    model.set_adapter("blend")
    model.eval()
    need(model.peft_config["blend"].r == 32, "soup rank")


def summarize(pred):
    groups = defaultdict(list)
    for r in pred:
        key = r["task"] + "/" + str(len(r["p"]))
        groups[key, r["seed"]].append(r)
        if r["task"] == "test_s26" and r["id"] != "test_s26_NCT05620641_124":
            groups["summer303/" + str(len(r["p"])), r["seed"]].append(r)
    metrics = defaultdict(dict)
    for (key, seed), rows in groups.items():
        scores = score_predictions(rows, len(rows[0]["p"]), bootstrap_B=200, seed=seed)
        metrics[key][str(seed)] = {
            k: v if not isinstance(v, float) or math.isfinite(v) else None for k, v in scores.items()
        }
    output = {}
    for key, seeds in metrics.items():
        need(set(seeds) == set(map(str, SEEDS)), "incomplete seeds")
        stats = {}
        for field in ["brier_endpoint", "logloss_endpoint", "accuracy", "macro_f1", "auroc_trial"]:
            vals = [r[field] for r in seeds.values()]
            if None not in vals:
                stats[field] = dict(mean=statistics.mean(vals), sample_variance=statistics.variance(vals))
        output[key] = dict(by_seed=seeds, aggregate=stats)
    return output


@torch.no_grad()
def evaluate(model, name, letters):
    model.eval()
    predictions = []
    accuracy = []
    for dataset in ("eval", "general"):
        data = sorted(load(dataset), key=lambda r: len(r["ids"]))
        for batch in batches(data, 8):
            z = last(model, [r["ids"] for r in batch])[:, letters].cpu()
            for logits, r in zip(z, batch, strict=True):
                if dataset == "general":
                    accuracy.append(int(logits.argmax().item() == r["y"]))
                    continue
                order = r["order"]
                prob = logits[: len(order)].softmax(-1).tolist()
                predictions.append(
                    dict(
                        id=r["id"],
                        task=r["task"],
                        nct=r["nct"],
                        seed=r["seed"],
                        y=r["y"],
                        p=[prob[order.index(i)] for i in range(len(order))],
                    )
                )
    predictions_dir = Path("predictions")
    predictions_dir.mkdir(exist_ok=True)
    output = predictions_dir / (name + ".jsonl")
    output.write_text("".join(dump(r) + "\n" for r in predictions))
    return dict(
        clinical=summarize(predictions), mmlu=dict(n=len(accuracy), accuracy=statistics.mean(accuracy))
    ), output


def publish(name, receipt, files):
    # Bucket mounts do not promise atomic rename. Write once and publish the hash last.
    path = Path(name + ".zip")
    receipt.update(bundle=os.environ["BOOT_SHA"], stage=name, elapsed_s=round(time.monotonic() - START, 2))
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("receipt.json", dump(receipt))
        for f in files:
            z.write(f, f.name)
    shutil.copyfile(path, EXCHANGE / path.name)
    (EXCHANGE / (name + ".sha256")).write_text(digest(path))


def main():
    from huggingface_hub import snapshot_download

    from model_io import load_release

    need(os.environ.get("REMOTE_RUN") == "1", "remote only")
    scripts = Path(__file__).resolve().parent
    workdir = Path(os.environ.get("TRAIN_WORKDIR", scripts)).resolve()
    need((workdir / "manifest.json").is_file(), "unpack the training bundle into TRAIN_WORKDIR")
    need(os.environ.get("BOOT_SHA") and EXCHANGE.is_dir(), "set BOOT_SHA and create TRAINING_EXCHANGE_DIR")
    os.chdir(workdir)
    need(torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(0), "one H200 required")
    torch.manual_seed(42)
    manifest = read("manifest.json")
    need(
        manifest["revision"] == REVISION
        and manifest["max_length"] == LIMIT
        and all(digest(k) == digest(scripts / k) == v for k, v in manifest["code"].items()),
        "bundle identity",
    )
    base = (
        BASE_DIR
        if (BASE_DIR / "config.json").is_file()
        else Path(
            snapshot_download(
                MODEL, revision=REVISION, token=False, allow_patterns=["*.json", "*.safetensors", "*.model"]
            )
        )
    )
    tokenizer(base / "tokenizer.json")
    need(read(base / "config.json")["eos_token_id"] == EOS, "base mismatch")
    model = load_release(base, True)
    reports = {}

    def score(name, files, history):
        scores, preds = evaluate(model, name, manifest["letters"])
        reports[name] = scores
        publish(name, dict(scores=scores, training=history), files + [preds])

    score("base", [], [])
    model = adapter(model)
    validate(model)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    history = [train(model, "sft", load("sft"))]
    first, files = checkpoint(model, "sft")
    score("sft", files, history)
    history.append(train(model, "offline", load("offline")))
    _, files = checkpoint(model, "offline")
    publish("offline", dict(training=history), files)
    history.append(train(model, "online", load("online")))
    _, files = checkpoint(model, "grpo")
    score("grpo", files, history)
    soup(model, first)
    _, files = checkpoint(model, "soup")
    score("soup", files, history)
    need(tuple(reports) == STAGES, "missing measurements")
    changes = {k: v["mmlu"]["accuracy"] - reports["base"]["mmlu"]["accuracy"] for k, v in reports.items()}
    publish(
        "complete",
        dict(
            reports=reports,
            retention_change=changes,
            training=history,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        ),
        [Path("manifest.json")],
    )


if __name__ == "__main__":
    main()
