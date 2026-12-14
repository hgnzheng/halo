"""One seed per invocation. The timer covers prompt loading, sampling, scoring and output."""

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace as NS
import yaml
import judge_transport
import scoring

ROOT = Path(__file__).resolve().parent


def unpack(row, response, track):
    if response.prompt_token_ids != row["ids"]:
        raise ValueError("prompt drift")
    task = row["task"]
    if task == "contrast":
        start, ids = row["offset"], row["ids"]
        lp = response.prompt_logprobs
        if len(lp) != len(ids) or not 0 < start < len(ids):
            raise ValueError("bad conditional span")
        value = sum(lp[i][ids[i]].logprob for i in range(start, len(ids)))
        if not math.isfinite(value):
            raise ValueError("nonfinite contrast score")
        return value
    (out,) = response.outputs
    if task in ("clinical", "MMLU-Pro"):
        letters = row["params"]["allowed_token_ids"]
        if len(out.token_ids) != 1 or out.token_ids[0] not in letters:
            raise ValueError("invalid answer token")
        logits = [out.logprobs[0][i].logprob for i in letters]
        if not all(map(math.isfinite, logits)):
            raise ValueError("nonfinite log probability")
        if task == "MMLU-Pro":
            return "ABCDEFGHIJ"[logits.index(max(logits))]
        p = [math.exp(max(-700, v - max(logits))) for v in logits]
        return [x / sum(p) for x in p]
    if out.finish_reason not in ("stop", "length"):
        raise ValueError("generation aborted")
    if task == "policy" and (out.finish_reason != "stop" or not out.text.strip()):
        raise ValueError("incomplete policy explanation")
    if track != "ft-inkling" and out.finish_reason == "length":
        return ""
    if track in ("ft-nemotron", "ft-gpt-oss") and (
        "<|" in out.text or "|>" in out.text
    ):
        return ""
    return out.text


def infer(engine, rows, seed, track, remote):
    if remote:

        def params(**kw):
            return NS(
                **dict(
                    dict(
                        allowed_token_ids=None, prompt_logprobs=None, stop_token_ids=[]
                    ),
                    **kw,
                )
            )
    else:
        from vllm import SamplingParams as params
    for i in range(0, len(rows), 128):
        batch = rows[i : i + 128]
        prompts = [dict(prompt_token_ids=r["ids"]) for r in batch]
        options = [params(seed=seed, **r["params"]) for r in batch]
        replies = engine.generate(prompts, options, use_tqdm=False)
        for row, reply in zip(batch, replies, strict=True):
            yield unpack(row, reply, track)


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--model", required=True)
    p.add_argument("--role", choices=["base", "finetuned"], required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", required=True, type=Path)
    a = p.parse_args()
    cfg = yaml.safe_load(a.config.read_bytes())
    meta = json.loads((ROOT / "protocol.json").read_bytes())
    track = cfg["track"]
    if track != meta["track"] or a.seed not in meta["seeds"] or not a.model:
        p.error("invalid track, model or seed")
    os.environ.update(
        VLLM_NO_USAGE_STATS="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        VLLM_ALLREDUCE_USE_SYMM_MEM="0",
    )
    a.out.mkdir(parents=True, exist_ok=True)
    remote = bool(os.getenv("VLLM_SERVER_URL"))
    native = (
        track == "ft-inkling"
        and not remote
        and os.getenv("INKLING_BACKEND", "halo") == "halo"
    )
    if native:
        model = scoring.load_native(a.model, a.role)
    else:
        model = judge_transport.engine(
            dict(meta["settings"], model=a.model, tokenizer=a.model)
        )
    setup = time.monotonic() - start
    clock = time.monotonic()
    signal.alarm(7100)
    packed = (ROOT / "tokens.json.gz").read_bytes()
    if hashlib.sha256(packed).hexdigest() != meta["token_file_sha256"]:
        raise ValueError("token archive changed")
    rows = [
        r
        for r in json.loads(gzip.decompress(packed))
        if r.get("seed", a.seed) == a.seed
    ]
    if len(rows) != cfg["requests_per_seed"]:
        raise ValueError("incomplete seed")
    if native:
        summary = scoring.native(model, a.seed)
    else:
        values = list(infer(model, rows, a.seed, track, remote))
        summary = scoring.evaluate(rows, values, a.seed, a.role)
    if summary["retention"]["n"] != 400:
        raise ValueError("incomplete retention panel")
    name = a.out / f"{a.role}-{a.seed}"
    name.with_suffix(".json").write_text(
        json.dumps(summary, allow_nan=False, sort_keys=True)
    )
    elapsed = time.monotonic() - clock
    if elapsed >= 7100:
        raise TimeoutError("seed exceeded budget")
    receipt = dict(
        track=track,
        role=a.role,
        seed=a.seed,
        model=a.model,
        protocol_sha256=hashlib.sha256(
            (ROOT / "protocol.json").read_bytes()
        ).hexdigest(),
        engine="server" if remote else "halo" if native else "vllm",
        requests=len(rows),
        setup_seconds=setup,
        elapsed_seconds=elapsed,
        retention=summary["retention"]["accuracy"],
        score=summary["score"],
    )
    name.with_suffix(".timing.json").write_text(json.dumps(receipt, allow_nan=False))
    print(json.dumps(receipt, allow_nan=False))
    signal.alarm(0)


if __name__ == "__main__":
    main()
