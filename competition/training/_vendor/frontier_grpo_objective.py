"""Group RL objectives (DAPO, CISPO, GSPO) and evidence-extraction utilities."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from math import fsum, isfinite, log
from pathlib import Path

ROSTER_SHA = "3dfabf1b3058c1c8911f7cc68d68049c1a093b392e246c1e0d3f74f8a82672fa"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@lru_cache(maxsize=1)
def roster():
    candidates = []
    if os.environ.get("CHRONOS_ROSTER_PATH"):
        candidates.append(Path(os.environ["CHRONOS_ROSTER_PATH"]))
    if os.environ.get("TRAINING_DATA_DIR"):
        data_root = Path(os.environ["TRAINING_DATA_DIR"])
        candidates.extend([data_root / "roster.json", data_root / "data" / "roster.json"])
    here = Path(__file__).resolve().parent
    candidates.extend([here / "data" / "roster.json", here.parent / "data" / "roster.json"])
    for path in candidates:
        if path.is_file():
            raw = path.read_bytes()
            if sha(raw) != ROSTER_SHA:
                raise ValueError("unverified training roster")
            return json.loads(raw)
    raise FileNotFoundError("Supply roster.json via CHRONOS_ROSTER_PATH or TRAINING_DATA_DIR")


METRICS = {
    "n": r"n|sample size",
    "HR": r"HR|hazard ratio",
    "p": r"p(?:[- ]?value)?",
    "ORR": r"ORR|(?:overall|objective) response rate",
    "PFS": r"PFS|progression[- ]free survival",
    "OS": r"OS|overall survival",
    "SAEs": r"SAEs?|serious adverse events?",
}
PATTERNS = {
    k: re.compile(
        rf"(?<!\w)(?:{v})\b\s*(?:(?:of|was|is|were|rate)\s*)?(?:[:=<>≤≥≈]+\s*)?(?:\d+(?:,\d{{3}})*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s*(?:%|months?\b|weeks?\b|days?\b|years?\b|patients?\b))?",
        re.IGNORECASE,
    )
    for k, v in METRICS.items()
}
PHASE = re.compile(r"\bphase[ -]*(?:[12]|ii?)[ab]?\b", re.IGNORECASE)


def extract(doc, drugs):
    text = doc["title"] + "\n" + doc["content"]
    fields = {k: list(dict.fromkeys(p.findall(text))) for k, p in PATTERNS.items()}
    fields = {k: v for k, v in fields.items() if v}
    specific = False
    for drug in drugs:
        if drug.casefold() in {"vehicle", "intervention", "standard therapy", "active comparator"}:
            continue
        term = re.compile(r"(?<!\w)" + re.escape(drug) + r"(?!\w)", re.IGNORECASE)
        for sentence in re.split(r"(?<=[.!?])\s+|\n", doc["content"]):
            context = doc["title"] + " " + sentence
            if (
                term.search(context)
                and PHASE.search(context)
                and any(p.search(sentence) for k, p in PATTERNS.items() if k != "n")
            ):
                specific = True
    return dict(
        url=doc["url"],
        valid_from=doc["valid_from"],
        title=doc["title"],
        phase=list(dict.fromkeys(PHASE.findall(text))),
        **fields,
    ), specific


def proper_score(p_A, observed_A, noise=0.01):
    if type(p_A) not in (int, float) or not 0 <= p_A <= 1 or observed_A not in (0, 1) or not 0 < noise < 0.5:
        raise ValueError("binary forecast required")
    brier = 1 - (p_A - observed_A) ** 2
    hit = p_A if observed_A else 1 - p_A
    q = noise + (1 - 2 * noise) * hit
    low = (1 - noise) * log(noise) + noise * log(1 - noise)
    span = (1 - 2 * noise) * log((1 - noise) / noise)
    bounded = ((1 - noise) * log(q) + noise * log(1 - q) - low) / span
    return (brier + max(0.0, min(1.0, bounded))) / 2


def turn_advantages(turns, valid, weight=0.35):
    pool = defaultdict(list)
    for path, keep in zip(turns, valid, strict=True):
        if keep:
            for state, credit in path:
                if not isfinite(credit):
                    raise ValueError("turn credit")
                pool[state].append(credit)
    means = {k: fsum(v) / len(v) for k, v in pool.items()}
    return [
        [weight * (c - means[s]) if keep else 0.0 for s, c in path]
        for path, keep in zip(turns, valid, strict=True)
    ]


def halo_turn_advantages(rows, valid, episode_rows, group_size):
    results = rows.rollout_results
    if not rows.per_turn or not any(r.trajectory and "chronos_turns" in r.trajectory.info for r in results):
        return episode_rows
    bonuses = []
    flags = valid.tolist()
    for start in range(0, len(results), group_size):
        paths = []
        for i in range(start, min(start + group_size, len(results))):
            count = rows.turns_per_traj[i]
            traj = results[i].trajectory
            if not flags[i]:
                paths.append([(None, 0.0)] * count)
                continue
            path = traj.info["chronos_turns"]
            if count != len(path):
                raise ValueError("lost assistant row in a valid trajectory")
            paths.append(path)
        for path in turn_advantages(paths, flags[start : start + len(paths)]):
            bonuses.extend(path)
    bonuses.extend([0.0] * rows.num_dummy_rows)
    if len(bonuses) != episode_rows.numel():
        raise ValueError("turn alignment")
    return episode_rows + episode_rows.new_tensor(bonuses)


@dataclass
class Objective:
    loss: object
    advantages: object
    kept: object
    opsm: object
    veto: object
    outside_band: object
    tokens: int
    skip_update: bool


def group_loss(
    new,
    old,
    rewards,
    mask,
    *,
    turn_ids=None,
    turns=None,
    valid=None,
    overlong=None,
    forced=None,
    mode="dapo",
    low=0.2,
    high=0.28,
    turn_weight=0.35,
    geo=None,
    veto_min=None,
    opsm_delta=None,
    breaker=None,
):
    import torch

    if not isfinite(turn_weight) or turn_weight < 0:
        raise ValueError("turn weight")
    if mode not in {"dapo", "cispo", "gspo", "gspo_token"} or not (0 < low < 1 and 0 < high < 1):
        raise ValueError("objective/clip")
    if geo is not None and not 0 < geo[0] < 1 < geo[1]:
        raise ValueError("band")
    if breaker is not None and not 0 < breaker <= 1:
        raise ValueError("breaker")
    if (veto_min is not None and not 0 < veto_min < 1) or (opsm_delta is not None and not opsm_delta > 0):
        raise ValueError("IS threshold")
    if new.ndim != 2 or new.shape != old.shape or new.shape != mask.shape or not new.is_floating_point():
        raise ValueError("logprob alignment")
    n = new.shape[0]

    def flag(value, default):
        x = torch.as_tensor([default] * n if value is None else value, dtype=torch.bool, device=new.device)
        if x.shape != (n,):
            raise ValueError("episode flags")
        return x

    mask = mask.to(new.device).bool()
    forced = torch.zeros_like(mask) if forced is None else forced.to(new.device).bool()
    if forced.shape != mask.shape or (forced & ~mask).any():
        raise ValueError("forced mask")
    eligible = flag(valid, True) & ~flag(overlong, False) & (mask & ~forced).any(-1)
    dtype = torch.float64 if new.dtype == torch.float64 else torch.float32
    r = torch.as_tensor(rewards, dtype=dtype, device=new.device).detach()
    if r.shape != (n,) or not torch.isfinite(r[eligible]).all():
        raise ValueError("reward")
    if eligible.sum() < 2 or r[eligible].max() == r[eligible].min():
        eligible = torch.zeros_like(eligible)
    baseline = r[eligible].mean() if eligible.any() else 0.0
    ep = torch.where(eligible, r - baseline, 0.0)
    active = mask & eligible[:, None]
    sampled = active & ~forced
    adv = ep[:, None].expand_as(new)
    if turns is not None:
        if mode == "gspo":
            raise ValueError("use gspo_token for per-turn credit")
        if turn_ids is None or turn_ids.shape != new.shape:
            raise ValueError("turn IDs")
        bonus = turn_advantages(turns, eligible.tolist(), turn_weight)
        extra = torch.zeros_like(adv)
        for i, b in enumerate(bonus):
            if eligible[i]:
                ids = turn_ids[i][active[i]]
                if ids.tolist() != sorted(ids.tolist()) or set(ids.tolist()) != set(range(len(b))):
                    raise ValueError("turn ID gap or order")
                extra[i, active[i]] = adv.new_tensor(b)[ids.long()]
        adv = adv + extra
    adv = adv.masked_fill(~sampled, 0.0)
    now = new.to(dtype).masked_fill(~sampled, 0.0)
    ref = old.detach().to(device=new.device, dtype=dtype).masked_fill(~sampled, 0.0)
    if (
        not (torch.isfinite(now).all() and torch.isfinite(ref).all())
        or (now > 1e-5).any()
        or (ref > 1e-5).any()
    ):
        raise ValueError("invalid log-probabilities")
    diff = now - ref
    mean = diff.sum(1) / sampled.sum(1).clamp_min(1)
    drift = mean.detach()
    no = torch.zeros_like(eligible)
    opsm = no if opsm_delta is None else (ep < 0) & (drift.abs() > opsm_delta)
    veto = no if veto_min is None else (diff.detach() < log(veto_min)).any(1)
    outside = no if geo is None else ((drift < log(geo[0])) | (drift > log(geo[1])))
    rejected = eligible & (opsm | veto | outside)
    kept = eligible & ~rejected
    frac = max(
        rejected.sum().item() / max(1, eligible.sum().item()),
        sampled[rejected].sum().item() / max(1, sampled.sum().item()),
    )
    skip = not kept.any().item() or (breaker is not None and frac > breaker)
    denom = int(active.sum())

    def clipped(log_ratio, a):
        ratio = log_ratio.exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("nonfinite importance ratio")
        return torch.minimum(ratio * a, ratio.clamp(1 - low, 1 + high) * a)

    if skip:
        loss = now.sum() * 0
    elif mode == "gspo":
        loss = -clipped(mean[kept], ep[kept]).sum() / eligible.sum()
    else:
        select = kept[:, None] & sampled
        if mode == "cispo":
            weight = diff.detach().clamp(log(1 - low), log(1 + high)).exp()
            terms = weight * adv * now
        else:
            lr = diff if mode == "dapo" else mean.detach()[:, None] + (now - now.detach())
            terms = clipped(lr.masked_fill(~select, 0.0), adv)
        loss = -terms[select].sum() / denom
    return Objective(loss, adv, kept, opsm, veto, outside, denom, skip)


def evidence_reward(turns):
    return max(-0.12, min(0.12, 0.25 * fsum(credit for _, credit in turns)))


def _observation_turns(key, path, cut, drugs):
    state = key
    seen, credited, urls = set(), set(), set()
    turns = []
    if len(path) % 2 != 1:
        raise ValueError("incomplete contrast")
    for action, observation in zip(path[:-1:2], path[1::2], strict=True):
        if action["role"] != "assistant" or observation["role"] != "user":
            raise ValueError("mismatched observation role")
        act = json.loads(action["content"])
        obs = json.loads(observation["content"])
        if obs["as_of"] != cut or act["tool"] != obs["tool"]:
            raise ValueError("mismatched observation")
        if "as_of" in act["args"] or set(act) != {"tool", "args"}:
            raise ValueError("action cannot supply a date")
        name = act["tool"]
        args = {k: v for k, v in act["args"].items() if k != "max_results"}
        sig = encode([name, args]).casefold()
        result = obs["result"]
        credit = 0.0
        if name == "query_registry_prior":
            if result["available_before"] != cut or (
                result["last_available"] and result["last_available"] >= cut
            ):
                raise ValueError("future prior")
        else:
            fetch = name == "fetch_clinical_page"
            if not result:
                credit = -0.08
            for hit in result:
                url = hit["url"]
                if (
                    date.fromisoformat(hit["valid_from"]).isoformat() != hit["valid_from"]
                    or hit["valid_from"] > cut
                ):
                    raise ValueError("future evidence")
                if fetch:
                    if url != args["url"] or url not in urls:
                        raise ValueError("unanchored fetch")
                    credit += 0.05
                else:
                    urls.add(url)
                if url not in credited and extract(hit, drugs)[1]:
                    credit += 0.12
                    credited.add(url)
        turns.append((state, -0.1 if sig in seen else min(0.17, credit)))
        seen.add(sig)
        state = sha(encode([state, act, obs]).encode())
    return turns + [(state, 0.0)]


def archived_turns(key, path, cut):
    target = roster()["targets"][key]
    if target["as_of"] != cut:
        raise ValueError("unknown forecast date")
    return _observation_turns(key, path, cut, target["drugs"])


def _ragged(new, old, counts, rewards, **kwargs):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    new, old = list(new), list(old)
    if len(new) != sum(counts) or len(old) != len(new):
        raise ValueError("turn count")
    a, b, t = [], [], []
    j = 0
    for count in counts:
        if not count:
            empty = new[0].new_empty((0,)) if new else torch.empty(0, requires_grad=True)
            a.append(empty)
            b.append(empty.detach())
            t.append(empty.long())
            continue
        ids = []
        for i in range(count):
            x, y = new[j + i], old[j + i]
            if x.ndim != 1 or not x.numel() or x.shape != y.shape:
                raise ValueError("assistant tokens")
            ids.append(torch.full_like(x, i, dtype=torch.long))
        a.append(torch.cat(new[j : j + count]))
        b.append(torch.cat(old[j : j + count]))
        t.append(torch.cat(ids))
        j += count
    labels = pad_sequence(t, batch_first=True, padding_value=-1)
    return group_loss(
        pad_sequence(a, batch_first=True),
        pad_sequence(b, batch_first=True),
        rewards,
        labels >= 0,
        turn_ids=labels,
        **kwargs,
    )
