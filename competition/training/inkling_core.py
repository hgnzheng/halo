"""Shared CPU preflight and single-device training primitives."""

import hashlib
import json
import math
from datetime import date
from pathlib import Path

MODEL = "thinkingmachines/Inkling-2-Mini-Base"
REVISION = "b733a3f3232b24bf3f8015d80ca16705d972d40a"
TOKENIZER_SHA = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
EOS, LIMIT, MAX_TURNS = 199999, 12288, 10
SEEDS = (42, 123, 2026)
STAGES = ("base", "sft", "grpo", "soup")
WC = {f"WC-{i:02}" for i in range(1, 9)}
TARGETS = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear|"
    r"(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj))"
)


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def dump(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def tokenizer(path):
    from tokenizers import Tokenizer

    need(digest(path) == TOKENIZER_SHA, "tokenizer revision")
    tok = Tokenizer.from_file(str(path))
    tok.no_padding()
    tok.no_truncation()
    need(tok.get_vocab_size() == 200058 and tok.token_to_id("<|endoftext|>") == EOS, "vocabulary")
    return tok


def ids(tok, s):
    result = tok.encode(s, add_special_tokens=False)
    need(not result.overflowing and 0 < len(result.ids) <= LIMIT, "token overflow")
    return result.ids


def encode(tok, messages, mask):
    """Re-render intact v4 text. Return half-open loss spans in input coordinates."""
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
            i > 0
            and enc.token_to_chars(i)[0] == a
            and enc.token_to_chars(j - 1)[1] == b
            and seq[j] == EOS
            and tok.decode(seq[i:j], skip_special_tokens=False) == text[a:b],
            "assistant boundary",
        )
        spans.append([i, j])
    return dict(ids=seq, spans=spans)


def positions(row):
    return [i for lo, hi in row["spans"] for i in range(lo, hi)]


def proper_score(p, y, noise=0.01):
    """Half Brier skill and half normalized log score after symmetric label noise.
    The same invertible channel transforms predictions and observations. Expected
    log regret is a positive multiple of KL, including at the simplex boundary.
    """
    k = len(p)
    need(
        k in (2, 3)
        and 0 <= y < k
        and all(0 <= x <= 1 for x in p)
        and abs(math.fsum(p) - 1) < 1e-7
        and 0 < noise < 1 / k,
        "invalid distribution",
    )
    brier = 1 - 0.5 * math.fsum((x - (i == y)) ** 2 for i, x in enumerate(p))
    scale = 1 - k * noise
    high = noise + scale
    floor = (1 - noise) * math.log(noise) + noise * math.log(high)
    logscore = math.fsum((noise + scale * (i == y)) * math.log(noise + scale * x) for i, x in enumerate(p))
    return 0.5 * brier + 0.5 * (logscore - floor) / (scale * math.log(high / noise))


def contrast_rewards(pair):
    need(
        pair["same_prompt"]
        and pair["chosen_index"] == 0
        and pair["rejected_index"] == 1
        and len(pair["completions"]) == 2
        and pair["completions"][0] != pair["completions"][1],
        "invalid comparison",
    )
    tags = set(pair["tags"])
    flags = {t for t in tags if t.startswith("WC-")}
    need(flags <= WC, "unknown violation")
    rewards = []
    for i, c in enumerate(pair["completions"]):
        a = json.loads(c[-1]["content"])
        p = a.get("probabilities")
        if p is None:
            p = [a["p_A"], 1 - a["p_A"]]
        need(len(p) == pair["num_options"], "option count")
        # Keep integrity independent of the probability report, including for
        # verified pairs whose two forecasts agree but whose evidence differs.
        penalty = int(i == 1 and bool(flags or "wc_violation" in tags))
        rewards.append(proper_score(p, pair["answer_index"]) - penalty)
    return rewards


def dapo(new, old, adv):
    """Unreduced losses. The caller divides the sum by all active batch tokens."""
    import torch

    need(new.shape == old.shape and new.ndim == 1 and len(new) > 0, "missing frozen scores")
    ratio = (new.float() - old.detach().float()).clamp(-20, 20).exp()
    return -torch.minimum(ratio * adv, ratio.clamp(1 - 0.20, 1 + 0.28) * adv)


def adapter(base):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS, bias="none", task_type="CAUSAL_LM"
    )
    return get_peft_model(base, cfg)


def validate(model):
    modules = [n for n, m in model.named_modules() if hasattr(m, "lora_A") and "default" in m.lora_A]
    ps = {k: p for k, p in model.named_parameters() if p.requires_grad}
    report = dict(
        attention=sum(".self_attn." in n for n in modules),
        gates=sum("_message_gate." in n for n in modules),
        parameters=sum(p.numel() for p in ps.values()),
    )
    need(
        len(ps) == 528
        and all("lora_" in n for n in ps)
        and report == dict(attention=120, gates=144, parameters=14942208),
        "incorrect adapter coverage",
    )
    return report


def replay_entry(action, obs, cut):
    need(
        date.fromisoformat(cut).isoformat() == obs["as_of"] == cut
        and set(action) == {"tool", "args"}
        and "as_of" not in action["args"]
        and action["tool"] == obs["tool"],
        "unbound reply",
    )
    result = obs["result"]
    if action["tool"] == "query_registry_prior":
        need(
            result["available_before"] == cut
            and (not result["last_available"] or result["last_available"] < cut),
            "future registry",
        )
        return [], None
    need(
        action["tool"] in {"search_clinical_web", "search_clinical_trials_prior", "fetch_clinical_page"},
        "unknown replay action",
    )
    url = action["args"].get("url") if action["tool"] == "fetch_clinical_page" else None
    for hit in result:
        need(
            date.fromisoformat(hit["valid_from"]) <= date.fromisoformat(cut)
            and (not url or hit["url"] == url),
            "future or unbound result",
        )
    return [h["url"] for h in result], url


def choices(task, seen):
    # The last decision is reserved for the forecast. Page fetches are legal
    # only after the associated search has surfaced their URL in this episode.
    legal = [
        i
        for i, prereq in enumerate(task["requires"])
        if i not in seen and (not prereq or seen.intersection(prereq))
    ]
    if len(seen) >= MAX_TURNS - 1:
        return []
    return legal + ([-1] if len(seen) >= 2 else [])
