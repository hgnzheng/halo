"""Reconcile archived policy categories and supply two explicit local controls."""

import json
from collections import Counter

from inkling_core import WC, contrast_rewards, dump, encode, need


def flagged(mapping):
    flags = {k.split()[0]: v for k, v in mapping.items() if k.startswith("WC-")}
    need(set(flags) == WC and all(type(v) is bool for v in flags.values()), "incomplete policy review")
    return {k for k, v in flags.items() if v}


def recover(pairs, source):
    # The compiler retained a binary penalty for some reviews. Rejoin the eight
    # original flags using the endpoint and exact final assistant response.
    def signature(key, c):
        return key, c[-1]["content"]

    by_reply = {}
    for g in source("ag_multifamily", "chronos_multifamily_grpo_contrast.jsonl"):
        r = g["rejected"]
        f = flagged(r["audit"]["remote_flags"])
        if f:
            by_reply[signature(r["id"], r["messages"])] = f
    decisions = {}
    for entry in source("ak_deep", "policy_checks.jsonl"):
        if entry["event"] == "result":
            answers = [t for t in entry["results"] if t["event_id"] == "e1"]
            if answers:
                decisions[entry["run_id"]] = flagged(
                    {x["name"]: x["flagged"] for x in answers[0]["policies"].values()}
                )
    for g in source("ak_deep", "deep_agent_grpo_pairs.jsonl"):
        if not g["verified"][1]:
            by_reply[signature(g["id"], g["completions"][1])] = decisions[g["verdicts"][1]]
    counts = Counter()
    for g in pairs:
        if "wc_violation" not in g["tags"]:
            continue
        fields = set(g["tags"]) & WC
        if g["source"] in ("AG", "AK"):
            fields.update(by_reply[signature(g["endpoint_key"], g["completions"][1])])
        need(fields, "missing policy category")
        counts.update(fields)
    return counts


# Keep the original probability, quote and prompt fixed. Revise reasoning only.
# These two choices have no independent reviewer verdict and never enter SFT.
REVISIONS = {
    "train_pre2025_NCT01435616_1714": dict(
        design="The protocol compares LY2605541 with glargine on HbA1c at 52 weeks. It lists this outcome as secondary and gives no testing margin.",
        forecast="Neither passage compares LY2605541 with glargine. I put the chance of meeting the registered HbA1c endpoint close to even.",
    ),
    "train_pre2025_NCT03493685_6071": dict(
        transfer="In S1, two participants on galactose and two on standard therapy had less proteinuria without an eGFR decline. S2 reports no significant difference in remission. S3 describes an endpoint without a result.",
        forecast="The responses in S1 give some reason for optimism, but they do not establish that sparsentan improves eGFR slope over irbesartan through week 108. I favor option B.",
    ),
}


def extra(tok, source, archive, graph, used, scan):
    roster = {r["id"]: r for r in source("y", "roster.jsonl")}
    supplement = []
    categories = Counter()
    for r in source("y", "chronos_full3181_wc_flagged_negatives.jsonl"):
        if r["id"] not in REVISIONS:
            continue
        ref = roster[r["id"]]
        n = r["nct_id"]
        need(
            n in archive
            and ref["alias_group"] == graph[n]
            and ref["nct_id"] == n
            and ref["as_of"] == r["as_of"]
            and ref["outcome"] in {"positive", "negative"}
            and r["as_of"] < "2025-01-01",
            "control roster",
        )
        used.add(n)
        y = int(ref["outcome"] == "negative")
        flags = flagged(r["audit"]["remote_flags"])
        need(
            flags == set(r["violated_policy_ids"])
            and flags & {"WC-04", "WC-08"}
            and abs((1 - r["soft_target_probs"][y]) ** 2 - r["brier"]) < 1.0e-8,
            "control mismatch",
        )
        messages = r["messages"]
        answer = json.loads(messages[-1]["content"])
        answer.update(REVISIONS[r["id"]])
        revised = dict(
            role="assistant", content=json.dumps(answer, ensure_ascii=False, separators=(",", ":"))
        )
        prompt = messages[:-1]
        group = dict(
            same_prompt=True,
            chosen_index=0,
            rejected_index=1,
            num_options=2,
            answer_index=y,
            tags=sorted(flags),
            completions=[[revised], messages[-1:]],
        )
        scan(dump([prompt, group]))
        paths = [encode(tok, prompt + c, [0] * len(prompt) + [1]) for c in group["completions"]]
        supplement.append(dict(paths=paths, rewards=contrast_rewards(group), origin="local_control"))
        categories.update(flags)
    need(len(supplement) == 2, "missing control")
    return supplement, categories
