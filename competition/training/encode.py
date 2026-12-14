"""Encode every sequence with the cached tokenizer and recover exact assistant spans."""

import hashlib
import json
import os
import sys
from collections import defaultdict
from math import ceil
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

ROOT = Path(os.environ.get("TRAINING_DATA_DIR", "competition/training/data"))
SCRATCH = Path(os.environ.get("TRAINING_SCRATCH_DIR", "competition/training/scratch"))
CAPS = (640, 800)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(p):
    with p.open("rb") as f:
        yield from map(json.loads, f)


def distribution(v, limit):
    s = sorted(v)
    excess = sum(x > limit for x in s)
    assert min(s) > 0 and not excess, (len(s), max(s), excess, limit)
    return dict(
        n=len(s),
        tokens=sum(s),
        p50=s[ceil(len(s) * 0.5) - 1],
        p95=s[ceil(len(s) * 0.95) - 1],
        max=s[-1],
        limit=limit,
        over_limit=excess,
        truncated=0,
        truncation_pct=0.0,
    )


def encode_track(track):
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == ""
        and not list(Path("/dev").glob("nvidia*"))
        and __debug__
    )
    spec = json.loads((ROOT / "jobs.json").read_bytes())[track]
    key = spec["native_key"]
    metadata = Path(os.environ.get("TRAINING_METADATA_DIR", "/metadata")) / track
    src = ROOT / "native" / key
    dest = SCRATCH / "native" / key
    dest.mkdir(parents=True, exist_ok=True)
    path = metadata / "tokenizer.json"
    config = metadata / "tokenizer_config.json"
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    assert tok.truncation is None and tok.padding is None
    meta = json.loads(config.read_bytes())
    frame = src / "chat_template.jinja"
    rollout = ROOT / spec["rollout_template"]
    jinja = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    frames = [jinja.from_string(p.read_text()) for p in (frame, rollout)]
    hashes = dict(
        tokenizer=sha(path),
        tokenizer_config=sha(config),
        template=sha(frame),
        rollout_template=sha(rollout),
    )
    assert hashes == spec["native_sha256"]
    lengths = defaultdict(list)
    spans = 0
    gpt = track == "ft-gpt-oss"

    def encode(msgs, day, gen=False):
        nonlocal spans
        opts = dict(
            messages=msgs,
            current_date=day,
            add_generation_prompt=gen,
            bos_token=meta.get("bos_token") or "",
            eos_token=meta["eos_token"],
            tools=[],
        )
        if not gen or frame == rollout:
            opts.update(enable_thinking=False, truncate_history_thinking=False)
        text = frames[int(gen)].render(**opts)
        enc = tok.encode(text, add_special_tokens=False)
        ids = enc.ids
        assert ids and not enc.overflowing
        if gpt:
            assert (
                "Reasoning: low" in text
                and day in text
                and text.endswith("<|start|>assistant" if gen else "<|return|>")
            )
        labels = [-100] * len(ids)
        actions = []
        cursor = 0
        for i, m in enumerate(msgs):
            body = m["content"].strip()
            start = text.index(body, cursor)
            if m["role"] == "assistant" and len(body) == 1 and track == "ft-inkling":
                start = text.rindex("Assistant\n") + len("Assistant\n")
            cursor = start + len(body)
            if m["role"] == "assistant":
                a = enc.char_to_token(start)
                b = enc.char_to_token(cursor - 1) + 1
                assert (
                    enc.token_to_chars(a)[0] == start
                    and enc.token_to_chars(b - 1)[1] == cursor
                    and tok.decode(ids[a:b], skip_special_tokens=False) == body
                ), (track, day, i, len(body))
                if gpt:
                    header = "<|channel|>final<|message|>"
                    a = enc.char_to_token(start - len(header))
                    b += 1
                    assert tok.decode(
                        ids[a:b], skip_special_tokens=False
                    ) == header + body + (
                        "<|return|>" if i == len(msgs) - 1 else "<|end|>"
                    )
                labels[a:b] = ids[a:b]
                actions.append([a, b])
        if gen:
            assert not actions and msgs[0]["role"] == "system"
            return dict(prompt_input_ids=ids)
        assert actions
        spans += len(actions)
        return dict(input_ids=ids, labels=labels, assistant_spans=actions)

    with (dest / "sft.jsonl").open("w") as f:
        for r in rows(ROOT / "sft_v41_train.jsonl"):
            item = encode(r["messages"], r["as_of"])
            assert len(item["assistant_spans"]) == sum(r["loss_mask"])
            lengths["sft"].append(len(item["input_ids"]))
            f.write(
                dump(
                    dict(item, id=r["id"], mode=r["mode"], loss_weight=r["loss_weight"])
                )
                + "\n"
            )
    with (dest / "offline.jsonl").open("w") as full, (
        dest / "selected_pairs.jsonl"
    ).open("w") as metaout:
        for i, g in enumerate(rows(ROOT / "grpo_v41_contrast.jsonl")):
            assert g["rank"] == i + 1
            draws = []
            for j, c in enumerate(g["completions"]):
                item = encode(g["prompt"] + c, g["as_of"])
                assert len(item["assistant_spans"]) == sum(g["loss_masks"][j])
                n = len(item["input_ids"])
                lengths["offline_pool"].append(n)
                for cap in CAPS:
                    if g["rank"] <= cap:
                        lengths["offline_" + str(cap)].append(n)
                draws.append(
                    dict(
                        item,
                        id=g["id"],
                        mode=g["mode"],
                        group_id=i,
                        draw=j,
                        group_size=2,
                        advantage=g["rewards"][j] - sum(g["rewards"]) / 2,
                    )
                )
            a, b = draws
            boundary = min(a["assistant_spans"][0][0], b["assistant_spans"][0][0])
            assert (
                boundary > 0 and a["input_ids"][:boundary] == b["input_ids"][:boundary]
            ), "context mismatch"
            if g["rank"] <= max(CAPS):
                for draw in draws:
                    full.write(dump(draw) + "\n")
                metaout.write(
                    dump(
                        {
                            k: g[k]
                            for k in (
                                "id",
                                "rank",
                                "same_prompt",
                                "rewards",
                                "loss_masks",
                                "curriculum_weight",
                                "sources",
                                "reward_gap",
                            )
                        }
                    )
                    + "\n"
                )
    with (dest / "env.jsonl").open("w") as f:
        for r in rows(ROOT / "env_grpo_v41_prompts_300.jsonl"):
            item = encode(r["messages"], r["as_of"], True)
            lengths["online_pool"].append(len(item["prompt_input_ids"]))
            f.write(dump(dict(item, endpoint_id=r["endpoint_id"])) + "\n")
    lengths["all"] = lengths["sft"] + lengths["offline_pool"] + lengths["online_pool"]
    print(track, {k: (len(v), max(v)) for k, v in lengths.items()}, flush=True)
    stats = {k: distribution(v, 8192) for k, v in lengths.items()}
    report = dict(
        lengths=stats,
        sha256=hashes,
        assistant_spans=spans,
        tokenizer_truncation=False,
        row_lengths_sha256=hashlib.sha256(dump(lengths).encode()).hexdigest(),
        native_pair_capacity=max(CAPS),
    )
    (dest / "lengths.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )


def dump(obj):
    return json.dumps(
        obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False
    )


if __name__ == "__main__":
    encode_track(sys.argv[1])
