"""Use the Harmony final channel directly. Only generated answer text leaves the worker."""

import json
import os
import sys
from pathlib import Path
from ek_halo import KIT, need, signature, save, load, cpu

CAP = 960
FINAL = "<|channel|>final<|message|>"
BASE_DIR = Path(os.environ.get("TRAINING_BASE_DIR", "/base"))


def encode_request(tok, r):
    text = tok.apply_chat_template(
        r["messages"], tokenize=False, add_generation_prompt=True
    )
    need(
        text.endswith("<|start|>assistant") and "Reasoning: low" in text,
        "Harmony header",
    )
    prefix = text + FINAL
    ids = tok.encode(prefix, add_special_tokens=False)
    if r["task"] == "contrast":
        full = tok.apply_chat_template(
            r["messages"] + r["completion"], tokenize=False, add_generation_prompt=False
        )
        need(full.startswith(prefix), "contrast boundary")
        ids = tok.encode(full, add_special_tokens=False)
    need(len(ids) + CAP <= 12288, "inference budget exceeded")
    return dict(
        ids=ids,
        offset=len(tok.encode(prefix, add_special_tokens=False))
        if r["task"] == "contrast"
        else None,
    )


def parameters(tok, r):
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    task = r["task"]
    seed = r["seed"]
    if task in ("clinical", "MMLU-Pro"):
        k = r.get("k", 10)
        letters = []
        for letter in "ABCDEFGHIJ"[:k]:
            (token,) = tok.encode(letter, add_special_tokens=False)
            letters.append(token)
        return SamplingParams(
            seed=seed,
            max_tokens=1,
            temperature=1.0,
            top_p=1.0,
            allowed_token_ids=letters,
            logprobs=k,
            logprob_token_ids=letters,
        )
    if task == "contrast":
        return SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0, seed=seed)
    kw = {}
    if task == "rollout":
        inference = r"Inference [A-Za-z][A-Za-z ',’-]* (may|might|could) [A-Za-z][A-Za-z ',’-]* \[S0\]"
        unknown = "Unknown (enrollment|power|effect|recruitment|follow-up|transfer|completion|disagreement)"
        prose = {"type": "string", "pattern": "^(" + unknown + "|" + inference + ")$"}
        if r["evidence"]:
            prose = {"anyOf": [prose, {"type": "string", "enum": r["evidence"]}]}
        props = {name: prose for name in ("completion", "timing", "transfer")}
        props["forecast"] = {"type": "string", "pattern": "^" + inference + "$"}
        props["design"] = {"type": "string", "enum": [r["design"]]}
        props["p_A"] = {"type": "number"}
        schema = dict(
            type="object",
            properties=props,
            required=list(props),
            additionalProperties=False,
        )
        kw.update(n=4, structured_outputs=StructuredOutputsParams(json=schema))
    return SamplingParams(
        **kw,
        seed=seed,
        max_tokens=CAP,
        temperature=0.85 if task == "rollout" else 0.2,
        top_p=0.95,
        stop_token_ids=[tok.convert_tokens_to_ids("<|return|>")],
        skip_special_tokens=True,
    )


def decode(r, tok, request, response, params):
    import math

    ids = request["ids"]
    need(
        list(response.prompt_token_ids) == ids and len(response.outputs) == params.n,
        "sampling coverage",
    )
    task = r["task"]
    if task == "contrast":
        scores = response.prompt_logprobs
        need(len(scores) == len(ids) > request["offset"], "conditional likelihood")
        lp = [scores[i][ids[i]].logprob for i in range(request["offset"], len(ids))]
        need(all(math.isfinite(v) for v in lp), "nonfinite likelihood")
        return sum(lp)
    if task in ("clinical", "MMLU-Pro"):
        out = response.outputs[0]
        need(len(out.token_ids) == 1, "expected one letter")
        logits = [out.logprobs[0][token].logprob for token in params.allowed_token_ids]
        need(all(math.isfinite(x) for x in logits), "missing letter log probability")
        p = [math.exp(max(-700, x - max(logits))) for x in logits]
        return (
            [x / sum(p) for x in p]
            if task == "clinical"
            else "ABCDEFGHIJ"[p.index(max(p))]
        )
    answers = []
    for out in response.outputs:
        need(
            out.finish_reason == "stop"
            and out.text.strip()
            and "<|" not in out.text
            and "|>" not in out.text,
            "unfinished or malformed generation",
        )
        if task == "rollout":
            sample = list(out.token_ids)
            if sample and sample[-1] in tok.all_special_ids:
                sample.pop()
            need(
                tok.decode(sample, skip_special_tokens=False) == out.text
                and 0 < len(sample) <= CAP,
                "rollout token drift",
            )
            answers.append(dict(text=out.text, ids=sample))
        else:
            answers.append(out.text)
    return answers if task == "rollout" else answers[0]


def settings(model):
    return dict(
        model=model,
        tokenizer=str(BASE_DIR),
        dtype="bfloat16",
        tensor_parallel_size=2,
        moe_backend="triton",
        max_model_len=12288,
        gpu_memory_utilization=0.88,
        seed=42,
        trust_remote_code=False,
        enable_prefix_caching=True,
    )


def main():
    from importlib.metadata import version

    need(version("vllm") == "0.32.0", "serving image mismatch")
    if sys.argv[1] == "validate":
        cpu()
        from vllm import platforms
        from vllm.platforms.cpu import CpuPlatform

        platforms.current_platform = CpuPlatform()
        from vllm.engine.arg_utils import EngineArgs
        from transformers import AutoTokenizer
        from ek_halo import OUT, lines

        args = EngineArgs(**settings(str(BASE_DIR)))
        need(args.tensor_parallel_size == 2, "TP2")
        tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
        tok.chat_template = (KIT / "sft/harmony_v3.jinja").read_text()
        tasks = set()
        for r, expected in zip(
            lines(KIT / "evaluation.jsonl"), lines(OUT / "eval.jsonl"), strict=True
        ):
            need(
                signature(encode_request(tok, r)["ids"]) == expected,
                "eval tokenizer drift",
            )
            if r["task"] not in tasks:
                parameters(tok, r)
                tasks.add(r["task"])
        import xgrammar as xgr

        count = 0
        for row in lines(OUT / "online.jsonl"):
            need(
                signature(encode_request(tok, row)["ids"]) == row["expected"],
                "rollout tokenizer drift",
            )
            params = parameters(tok, row)
            xgr.Grammar.from_json_schema(json.dumps(params.structured_outputs.json))
            need(params.n == 4 and params.max_tokens < 1024, "rollout settings")
            count += 1
        need(count == 300, "missing schemas")
        save(
            OUT / "serve.json",
            dict(
                vllm=version("vllm"), tp=2, schemas=count, tasks=sorted(tasks), cap=CAP
            ),
        )
        return
    need(
        os.getenv("EK_EXECUTE") == "1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1",
        "allocation",
    )
    from vllm import LLM

    model, src, dst = sys.argv[1:]
    llm = LLM(**settings(model))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
    tok.chat_template = (KIT / "sft/harmony_v3.jinja").read_text()
    rows = load(Path(src))
    results = []
    for start in range(0, len(rows), 192):
        batch = rows[start : start + 192]
        prompts = [encode_request(tok, r) for r in batch]
        params = [parameters(tok, r) for r in batch]
        for r, req in zip(batch, prompts, strict=True):
            need(signature(req["ids"]) == r["expected"], "train/serve prompt drift")
        answers = llm.generate(
            [dict(prompt_token_ids=x["ids"]) for x in prompts], params, use_tqdm=False
        )
        results.extend(
            decode(r, tok, x, y, p)
            for r, x, y, p in zip(batch, prompts, answers, params, strict=True)
        )
    save(Path(dst), results)


if __name__ == "__main__":
    main()
