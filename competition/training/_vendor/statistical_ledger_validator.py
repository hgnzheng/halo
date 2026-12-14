"""Host-side ledger extension and local preflight for a single final forecast.

Before folding, call extend_ledger(state, target, originals, spans). The host supplies
the registered target and exact excerpts from the dated sources, keyed by S0, S1, ...
S0 is the protocol. For a repeated page keep the earlier source number and excerpts.
Pass the returned tagged observation to validate with the final answer. Never accept
an agent-supplied ledger. The CLI reads one JSON object with ledger and answer on stdin.
Only the host can determine whether the registered fields and supplied spans are apt.
"""

import json
import math
import re
import sys
from datetime import date

TARGET = ("endpoint", "time", "population", "comparator")
FIELDS = ("completion", "timing", "transfer", "design", "forecast")
OPEN, CLOSE = "<" + "evidence_ledger>", "</" + "evidence_ledger>"
SEP = " || "
UNKNOWN = {
    "Unknown enrollment",
    "Unknown power",
    "Unknown effect",
    "Unknown recruitment",
    "Unknown follow-up",
    "Unknown transfer",
    "Unknown completion",
    "Unknown disagreement",
}
CITE = re.compile(r"(.+) \[(S(?:0|[1-9]\d*))\]")
# Inference clauses are deliberately qualitative. Report values only in host spans.
RESTRICTED = re.compile(
    r"\d|[%=<>≤≥±×]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|"
    r"sixty|seventy|eighty|ninety|hundred|thousand|million|half|twice|double[ds]?|percent|"
    r"hr|rr|or[ ]+of|n|p|p[- ]?value|hazard ratio|odds ratio|confidence interval|"
    r"power(?:ed)?|underpowered|sample|enrollment|enrolment|cohort size|small|large|"
    r"endpoint|outcome|comparator|control arm|population|weeks?|months?|days?|years?|"
    r"certain(?:ly)?|guarantee\w*|will|proved?|observed|significant\w*|reported|showed|was|were)\b",
    re.IGNORECASE,
)


class Invalid(ValueError):
    """Validation failures contain a rule name, never the original text."""


def require(cond, rule):
    if not cond:
        raise Invalid(rule)


def unique(items):
    obj = dict(items)
    require(len(items) == len(obj), "duplicate field")
    return obj


def parse(raw):
    if type(raw) is str:
        try:
            return json.loads(
                raw, object_pairs_hook=unique, parse_constant=lambda _: None
            )
        except json.JSONDecodeError:
            raise Invalid("invalid JSON") from None
    return raw


def day(text):
    try:
        require(
            type(text) is str and date.fromisoformat(text).isoformat() == text,
            "invalid date",
        )
    except ValueError:
        raise Invalid("invalid date") from None
    return text


def phrase(s):
    return (
        type(s) is str
        and bool(s.strip())
        and s == s.strip()
        and not re.search(
            r"[\r\n\x00-\x1f]|\|\||\[S\d+\]|</?evidence_ledger", s, re.IGNORECASE
        )
    )


def ids(state):
    require(type(state) is dict and type(state.get("sources")) is list, "ledger")
    cut = day(state.get("as_of"))
    require(
        type(state.get("k", 2)) is int and state.get("k", 2) in (2, 3), "option count"
    )
    known = {"S0"}
    for d in state["sources"]:
        require(
            type(d) is dict and type(d.get("id")) is int and d["id"] > 0,
            "source number",
        )
        sid = f"S{d['id']}"
        require(
            sid not in known and day(d.get("valid_from")) <= cut,
            "duplicate or late source",
        )
        known.add(sid)
    return known


def check_ledger(state):
    known = ids(state)
    t = state.get("target")
    spans = state.get("spans")
    require(
        type(t) is dict and set(t) == set(TARGET) and all(phrase(t[k]) for k in TARGET),
        "target fields",
    )
    require(type(spans) is dict and set(spans) == known, "source coverage")
    for values in spans.values():
        require(type(values) is list and all(phrase(v) for v in values), "bad span")
    require(all(t[k] in spans["S0"] for k in TARGET), "protocol anchors")
    return spans


def extend_ledger(state, target, originals, spans):
    """Append two keys and keep prior ledger fields intact. Use the original source texts."""
    known = ids(state)
    require(
        type(originals) is dict
        and set(originals) == known
        and all(type(v) is str for v in originals.values()),
        "source coverage",
    )
    require(
        type(target) is dict
        and type(spans) is dict
        and set(spans) == known
        and all(type(v) is list for v in spans.values()),
        "span lists",
    )
    require(
        set(target) == set(TARGET) and all(phrase(t) for t in target.values()),
        "target fields",
    )
    new = dict(state, target=target, spans={k: list(v) for k, v in spans.items()})
    for k in TARGET:
        if target[k] not in new["spans"]["S0"]:
            new["spans"]["S0"].append(target[k])
    check_ledger(new)
    for sid, quotes in new["spans"].items():
        for text in quotes:
            # A truncated numeral can be a substring of an unrelated value.
            require(
                re.search(
                    r"(?<!\w)" + re.escape(text) + r"(?!\w|[.,]\d|%)", originals[sid]
                ),
                "span absent from source",
            )
    if "spans" in state or "target" in state:
        old = state.get("spans", {})
        require(
            state.get("target") == target
            and type(old) is dict
            and all(
                k in known and type(v) is list and all(t in new["spans"][k] for t in v)
                for k, v in old.items()
            ),
            "lost evidence",
        )
    return (
        OPEN
        + json.dumps(
            new, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).replace("<", "\\u003c")
        + CLOSE
    )


def target_line(state):
    return "Target " + " / ".join(state["target"][k] for k in TARGET) + " [S0]"


def validate(ledger, answer):
    """Return True or raise Invalid. Input ledger comes from the trusted host only."""
    if type(ledger) is str and ledger.startswith(OPEN):
        require(
            ledger.endswith(CLOSE) and ledger.count(OPEN) == ledger.count(CLOSE) == 1,
            "ledger boundary",
        )
        ledger = ledger.removeprefix(OPEN).removesuffix(CLOSE)
    state = parse(ledger)
    spans = check_ledger(state)
    obj = parse(answer)
    require(type(obj) is dict, "answer object")
    extra = set(obj) - set(FIELDS)
    require(
        set(FIELDS) <= set(obj)
        and extra in ({"p_A"}, {"probabilities", "source", "quote"}),
        "answer fields",
    )

    def probability(p):
        return type(p) in (float, int) and 0 <= p <= 1

    if "p_A" in obj:
        require(state.get("k", 2) == 2 and probability(obj["p_A"]), "probability")
    else:
        require(
            all(type(obj[k]) is str and len(obj[k].split()) >= 5 for k in FIELDS)
            and len({obj[k] for k in FIELDS}) == 5,
            "collection rationale",
        )
        p = obj["probabilities"]
        require(
            type(p) is list
            and len(p) in (2, 3)
            and len(p) == state.get("k", 2)
            and all(probability(v) and 0 < v < 1 for v in p)
            and abs(math.fsum(p) - 1) < 1e-6,
            "simplex",
        )
        sid, q = obj["source"], obj["quote"]
        require(
            type(sid) is str
            and sid in spans
            and phrase(q)
            and not re.search(r'[“”"]', q)
            and len(q) >= 15
            and 5 <= len(q.split()) <= 12
            and any(q in span for span in spans[sid]),
            "quote binding",
        )
    require(obj["design"] == target_line(state), "WC-03 target mismatch")
    for k in ("completion", "timing", "transfer", "forecast"):
        text = obj[k]
        require(type(text) is str and text.strip(), "empty rationale")
        judgments = 0
        for clause in text.split(SEP):
            if clause in UNKNOWN:
                continue
            m = CITE.fullmatch(clause)
            require(
                m is not None and m[2] in spans, "WC-02 missing or unknown citation"
            )
            body, sid = m.groups()
            if body.startswith("Evidence "):
                require(
                    body.removeprefix("Evidence ") in spans[sid],
                    "WC-02 or WC-06 unsupported span",
                )
            else:
                require(body.startswith("Inference "), "untyped claim")
                claim = body.removeprefix("Inference ")
                require(
                    phrase(claim)
                    and re.fullmatch(r"[A-Za-z][A-Za-z '’,-]+", claim)
                    and re.search(r"\b(?:may|might|could)\b", claim, re.IGNORECASE)
                    and not RESTRICTED.search(claim)
                    and spans[sid],
                    "WC-06 ungrounded inference",
                )
                judgments += 1
        if k == "forecast":
            require(judgments > 0, "missing conditional forecast")
    return True


def main():
    try:
        env = parse(sys.stdin.read())
        require(
            type(env) is dict and set(env) == {"ledger", "answer"},
            "expected ledger and answer",
        )
        validate(env["ledger"], env["answer"])
    except Invalid as exc:
        print(json.dumps({"valid": False, "reason": str(exc)}))
        return 1
    print(json.dumps({"valid": True}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
