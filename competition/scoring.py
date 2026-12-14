"""Use Halo for the packed base and adapter. A compatible token server can serve either role."""

import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
import inkling_judge_eval as ink


def load_native(model, role):
    import torch

    base = ink.resolve_base(
        model if role == "base" else os.environ.get("BASE_MODEL", ink.MODEL)
    )
    tok = ink.tokenizer(base)
    torch.manual_seed(42)
    net = ink.load_release(base, "cuda")
    if role == "finetuned":
        net = ink.attach_adapter(net, Path(model))
    return net, tok


def summarize(rows, answers, data, seed):
    ink.require(
        ink.roster(rows, [seed]) == ink.clinical_roster(data), "clinical roster drift"
    )
    results = ink.summarize(rows)
    return dict(
        score=results["dev_s25/2"]["by_seed"][str(seed)]["auroc_trial"],
        panels=results,
        retention=ink.retention.score(ink.retention.load_panel(), answers),
        predictions=rows,
    )


@contextmanager
def decode_batches(net):
    """Keep grouped experts for large batches on the pinned Halo image."""
    import torch

    device = next(net.parameters()).device
    gib = (
        torch.cuda.get_device_properties(device).total_memory / 2**30
        if device.type == "cuda"
        else 0
    )
    base = net.get_base_model() if hasattr(net, "get_base_model") else net
    if (
        gib < 75
        or os.getenv("INKLING_REFERENCE_DECODE") == "1"
        or not hasattr(base, "_optimize_model_for_decode")
        or "_optimize_model_for_decode" in vars(base)
        or base.config.text_config._experts_implementation != "grouped_mm"
    ):
        yield 8
        return

    # Transformers 5.24.1 otherwise gathers 8 expert matrices per row per
    # projection during GPU decode. Shadow only this instance, including PEFT.
    base._optimize_model_for_decode = nullcontext
    try:
        if gib >= 120:
            # Sorted BFCL batches of 56 and 24 keep padded prompts below 22k.
            yield {"GSM8K": 100, "IFEval": 80, "BFCL": 56, "MMLU-Pro": 8}
        else:
            yield {"GSM8K": 32, "IFEval": 32, "BFCL": 16, "MMLU-Pro": 8}
    finally:
        del base._optimize_model_for_decode


def native(model, seed):
    import torch

    start = time.monotonic()

    def log(msg):
        print(
            f"[inkling seed={seed} +{time.monotonic() - start:.2f}s] {msg}", flush=True
        )

    net, tok = model
    data = ink.clinical_data(ink.PACKED)
    c, g, letters = ink.prepare(tok, data, [seed], ink.retention.load_panel())
    with torch.no_grad():
        t = time.monotonic()
        log(f"clinical start rows={len(c)} batch=8")
        rows = ink.predict(net, c, letters, 8)
        log(f"clinical done rows={len(rows)} seconds={time.monotonic() - t:.2f}")
        with decode_batches(net) as sizes:
            answers = ink.predict_general(net, tok, g, letters, sizes, progress=log)
    t = time.monotonic()
    summary = summarize(rows, answers, data, seed)
    log(f"scoring done seconds={time.monotonic() - t:.2f}")
    return summary


def evaluate(rows, values, seed, role):
    data = ink.clinical_data(ink.PACKED)
    clinical = [r for r in data if r["seed"] == seed]
    preds = []
    it = iter(zip(rows, values, strict=True))
    for r in clinical:
        item, q = next(it)
        ink.require(item["ids"] == r["ids"], "token mismatch")
        p = [q[r["order"].index(i)] for i in range(len(q))]
        preds.append(
            dict(id=r["id"], seed=seed, task=r["task"], nct=r["nct"], y=r["y"], p=p)
        )
    answers = []
    for r in ink.retention.load_panel():
        item, text = next(it)
        ink.require(item["task"] == r["task"], "retention order")
        answers.append(dict(id=r["id"], response=text))
    ink.require(not list(it), "extra predictions")
    return summarize(preds, answers, data, seed)
