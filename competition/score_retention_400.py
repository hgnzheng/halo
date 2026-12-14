"""Score the 400-item panel from JSONL predictions or run reference checks offline."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PANEL = ROOT / "real_retention_panel_400.jsonl"
PANEL_SHA = "724f00969fb49c5279c70257ec5616b0d0dccbfb1989db6fe00aa08c417fc22c"
COUNTS = {"GSM8K": 100, "MMLU-Pro": 140, "IFEval": 80, "BFCL": 80}
LETTERS = "ABCDEFGHIJ"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    out = {}
    for k, v in pairs:
        require(isinstance(k, str) and k not in out, "invalid or duplicate key")
        out[k] = v
    return out


def reject_constant(value):
    raise ValueError("non-finite number")


def decode(text):
    return json.loads(text, object_pairs_hook=unique, parse_constant=reject_constant)


def load_panel(path=PANEL):
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == PANEL_SHA, "unexpected panel checksum")
    rows = [decode(line) for line in data.splitlines()]
    require(
        Counter(r["task"] for r in rows) == COUNTS
        and len({r["id"] for r in rows}) == 400,
        "panel coverage",
    )
    return rows


def compare(actual, expected, relation):
    if relation == "at least":
        return actual >= expected
    require(relation == "less than", "unknown count relation")
    return actual < expected


@lru_cache(maxsize=1)
def language_factory():
    from vendor.langdetect import PROFILES_DIRECTORY, DetectorFactory

    factory = DetectorFactory()
    factory.set_seed(0)
    factory.load_profile(PROFILES_DIRECTORY)
    return factory


def instruction(rule, kw, text):
    """Strict per-instruction checks for the twelve sampled families."""
    s = text.strip()
    if not s:
        return False
    if rule == "length_constraints:number_words":
        return compare(len(re.findall(r"\w+", text)), kw["num_words"], kw["relation"])
    if rule == "detectable_format:number_bullet_lists":
        n = sum(
            len(re.findall(pat, text, re.MULTILINE))
            for pat in (r"^\s*\*[^*].*$", r"^\s*-.*$")
        )
        return n == kw["num_bullets"]
    if rule == "detectable_format:title":
        return any(
            m.lstrip("<").rstrip(">").strip() for m in re.findall(r"<<[^\n]+>>", text)
        )
    if rule == "detectable_format:json_format":
        for prefix in (
            "```json",
            "```Json",
            "```JSON",
            "```",
        ):
            s = s.removeprefix(prefix)
        try:
            json.loads(s.removesuffix("```").strip())
            return True
        except (ValueError, RecursionError):
            return False
    if rule == "punctuation:no_comma":
        return "," not in text
    if rule == "startend:quotation":
        return len(s) > 1 and s.startswith('"') and s.endswith('"')
    if rule == "startend:end_checker":
        return s.strip('"').lower().endswith(kw["end_phrase"].strip().lower())
    if rule == "keywords:existence":
        return all(re.search(w, text, re.IGNORECASE) for w in kw["keywords"])
    if rule == "keywords:forbidden_words":
        return not any(
            re.search(r"\b" + w + r"\b", text, re.IGNORECASE)
            for w in kw["forbidden_words"]
        )
    if rule == "keywords:frequency":
        return compare(
            len(re.findall(kw["keyword"].strip(), text, re.IGNORECASE)),
            kw["frequency"],
            kw["relation"],
        )
    if rule in ("change_case:english_lowercase", "change_case:english_capital"):
        from vendor import langdetect

        if not (text.isupper() if rule.endswith("capital") else text.islower()):
            return False
        detector = language_factory().create()
        detector.set_max_text_length(len(text))
        try:
            detector.append(text)
            return detector.detect() == "en"
        except langdetect.LangDetectException:
            return True
    raise ValueError("unimplemented IFEval rule " + rule)


def instructions(row):
    rules, params = row["instruction_id_list"], row["kwargs"]
    require(rules and len(rules) == len(params), "malformed instruction list")
    return zip(rules, params, strict=True)


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    require(isinstance(node, ast.Attribute), "expected a function name")
    return dotted(node.value) + "." + node.attr


def literal(node):
    if isinstance(node, ast.Dict):
        return unique(
            (literal(k), literal(v))
            for k, v in zip(node.keys, node.values, strict=True)
        )
    if isinstance(node, ast.List):
        return [literal(v) for v in node.elts]
    require(isinstance(node, (ast.UnaryOp, ast.Constant)), "nonliteral argument")
    value = ast.literal_eval(node)
    require(type(value) in (str, int, float, bool, type(None)), "invalid argument")
    return value


def parse_calls(text):
    """Parse keyword-only Python calls or structured JSON. Never execute a call."""
    try:
        result = decode(text)
    except json.JSONDecodeError:
        root = ast.parse(text, mode="eval").body
        nodes = root.elts if isinstance(root, (ast.List, ast.Tuple)) else [root]
        pairs = []
        for node in nodes:
            require(
                isinstance(node, ast.Call) and not node.args, "expected named arguments"
            )
            pairs.append(
                (
                    dotted(node.func),
                    unique((x.arg, literal(x.value)) for x in node.keywords),
                )
            )
        return pairs
    calls = []
    for item in result if isinstance(result, list) else [result]:
        require(isinstance(item, dict), "invalid call")
        if set(item) == {"name", "arguments"}:
            name, args = item["name"], item["arguments"]
            if isinstance(args, str):
                args = decode(args)
        else:
            ((name, args),) = item.items()
        require(isinstance(name, str) and isinstance(args, dict), "invalid signature")
        calls.append((name, args))
    return calls


def equal_value(actual, gold, spec):
    """BFCL alternatives are typed. In particular true is distinct from 1."""
    if spec.get("type") == "float":
        return type(actual) in (int, float) and actual == gold
    if type(actual) is not type(gold):
        return False
    if isinstance(gold, list):
        return len(actual) == len(gold) and all(
            equal_value(x, y, spec.get("items", {})) for x, y in zip(actual, gold)
        )
    return actual == gold


def match_call(call, goal, functions):
    name, args = call
    if name not in goal or name not in functions:
        return False
    params = functions[name]
    choices = goal[name]
    if (
        not set(params["required"])
        <= args.keys()
        <= choices.keys()
        <= params["properties"].keys()
    ):
        return False
    for key, alternatives in choices.items():
        # An empty string in possible_answer is BFCL's omission marker.
        if key not in args:
            if "" not in alternatives:
                return False
        elif not any(
            v != "" and equal_value(args[key], v, params["properties"][key])
            for v in alternatives
        ):
            return False
    return True


def bfcl(row, text):
    try:
        calls = parse_calls(text.strip())
    except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
        return False
    goals = row["ground_truth"]
    if len(calls) != len(goals):
        return False
    functions = {f["name"]: f["parameters"] for f in row["function"]}
    edges = [
        [i for i, g in enumerate(goals) if match_call(call, g, functions)]
        for call in calls
    ]
    # One call per reference. A greedy comparison fails for overlapping alternatives.
    owner = {}

    def assign(j, visited):
        for i in edges[j]:
            if i not in visited:
                visited.add(i)
                if i not in owner or assign(owner[i], visited):
                    owner[i] = j
                    return True
        return False

    return all(assign(j, set()) for j in range(len(calls)))


def grade(row, text):
    if not isinstance(text, str) or not text.strip():
        return False
    task = row["task"]
    if task == "GSM8K":
        final = text.rsplit("####", 1)[-1].strip()
        if not re.fullmatch(
            r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?", final
        ):
            return False
        try:
            return Decimal(final.replace(",", "")) == Decimal(
                row["answer"].replace(",", "")
            )
        except InvalidOperation:
            return False
    if task == "MMLU-Pro":
        return (
            text.strip() == row["answer"]
            and row["answer"] in LETTERS
            and len(row["answer"]) == 1
        )
    if task == "IFEval":
        return all(instruction(rule, kw, text) for rule, kw in instructions(row))
    require(task == "BFCL", "unknown benchmark")
    return bfcl(row, text)


def reference(row):
    if row["task"] == "IFEval":
        from ifeval_controls import positive

        return positive(row)
    if row["task"] != "BFCL":
        return row["answer"]
    calls = []
    for goal in row["ground_truth"]:
        ((name, choices),) = goal.items()
        args = {k: vs[0] for k, vs in choices.items() if vs[0] != ""}
        calls.append({"name": name, "arguments": args})
    return json.dumps(calls, ensure_ascii=False)


def score(panel, predictions):
    outputs = unique((p["id"], p["response"]) for p in predictions)
    require(
        outputs.keys() == {r["id"] for r in panel} and len(outputs) == len(panel),
        "prediction coverage",
    )
    totals, correct = Counter(), Counter()
    wrong = []
    for r in panel:
        task = r["task"]
        totals[task] += 1
        if grade(r, outputs[r["id"]]):
            correct[task] += 1
        else:
            wrong.append(r["id"])
    n = len(panel)
    return {
        "n": n,
        "correct": n - len(wrong),
        "accuracy": (n - len(wrong)) / n,
        "incorrect_ids": wrong,
        "by_task": {
            k: {"n": v, "correct": correct[k], "accuracy": correct[k] / v}
            for k, v in totals.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", "--retention-panel", type=Path, default=PANEL)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--gold",
        "--self-test",
        action="store_true",
        help="check official labels and IFEval positive controls",
    )
    mode.add_argument(
        "--predictions", type=Path, help="one JSON object with id and response per line"
    )
    a = parser.parse_args()
    rows = load_panel(a.panel)
    if a.gold:
        preds = [{"id": r["id"], "response": reference(r)} for r in rows]
    else:
        preds = map(decode, a.predictions.read_bytes().splitlines())
    result = score(rows, preds)
    if a.gold:
        result.update(
            check="320 upstream answer keys and 80 IFEval constraint controls"
        )
    print(json.dumps(result, sort_keys=True))
    if a.gold and result["incorrect_ids"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
