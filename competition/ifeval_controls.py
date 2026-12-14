"""Test inputs only. IFEval's public references are constraints, with no gold prose.

Exercise each predicate using prompt words and the public keyword/count fields.
These strings never enter the panel, model inputs, or model accuracy reports.
"""

import json
import re


def positive(row):
    words = re.findall(r"\w+", row["prompt"])
    required = []
    forbidden = set()
    lower, upper = 1, len(words)
    bullets = 0
    ending = ""
    for kw in row["kwargs"]:
        required.extend(kw.get("keywords", []))
        forbidden.update(w.lower() for w in kw.get("forbidden_words", []))
        if "frequency" in kw:
            if kw["relation"] == "at least":
                required.extend([kw["keyword"]] * kw["frequency"])
            forbidden.add(kw["keyword"].lower())
        if "num_words" in kw:
            if kw["relation"] == "at least":
                lower = kw["num_words"]
            else:
                upper = kw["num_words"] - 1
        bullets = kw.get("num_bullets", bullets)
        ending = kw.get("end_phrase", ending)
    clean = [w for w in words if not any(x in w.lower() for x in forbidden)]
    n = max(lower, min(len(clean), upper))
    body = " ".join(
        required + [clean[i % len(clean)] for i in range(max(0, n - len(required)))]
    )
    rules = row["instruction_id_list"]
    if bullets:
        body = "\n".join("* " + body for _ in range(bullets))
    if "detectable_format:title" in rules:
        body = f"<<{body}>>"
    if "detectable_format:json_format" in rules:
        body = json.dumps([body])
    if "startend:quotation" in rules:
        body = '"' + body + '"'
    if "change_case:english_lowercase" in rules:
        body = body.lower()
    if "change_case:english_capital" in rules:
        body = body.upper()
    return (body + " " + ending).strip()
