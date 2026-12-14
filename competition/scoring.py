"""Pool all orderings and estimate temperatures on development trials alone."""

import json
from pathlib import Path
import numpy as np
import chronos_antithetic_eval as cz
import score_retention_400 as retention

ROOT = Path(__file__).resolve().parent


def evaluate(rows, values, seed, role):
    panel = json.loads((ROOT / "panel.json").read_bytes())
    it = iter(zip(rows, values, strict=True))
    forecasts = []
    for item in panel:
        pairs = [next(it) for _ in range(item["k"])]
        if not all(r["task"] == "clinical" and len(x) == item["k"] for r, x in pairs):
            raise ValueError("clinical order")
        first = [x for r, x in pairs]
        forecasts.append(
            dict(
                item,
                first=first,
                raw=cz.pool(first).tolist(),
                second=None,
                used_evidence=False,
            )
        )
    frozen = ROOT / "fits.json"
    fit = {}
    for k, count in (("2", 808), ("3", 49)):
        dev = [r for r in forecasts if r["split"] == cz.DEV and str(r["k"]) == k]
        if len(dev) != count:
            raise ValueError("development count")
        if frozen.exists():
            table = json.loads(frozen.read_bytes())[role]
            if "T" in table:
                fit[k] = dict(
                    T=table["T"][k],
                    excluded_T=dict(
                        zip(map(str, range(5)), table["excluded_T"][k], strict=True)
                    ),
                    b=table["b"],
                    fit_split=table["fit_split"],
                )
            else:
                fit[k] = table[str(seed)][k]
        else:
            fit[k], _ = cz.calibrator(dev, np.asarray([r["raw"] for r in dev]))
        if (
            fit[k]["b"] != 0
            or fit[k]["fit_split"] != cz.DEV
            or len(fit[k]["excluded_T"]) != 5
        ):
            raise ValueError("invalid calibration")
    for r in forecasts:
        calibration = fit[str(r["k"])]
        t = (
            calibration["excluded_T"][str(r["fold"])]
            if r["split"] == cz.DEV
            else calibration["T"]
        )
        r["p"] = cz.temperature_only(np.array(r["raw"]), t).tolist()
    exam = retention.load_panel()
    answers = []
    for item in exam:
        row, text = next(it)
        if row["task"] != item["task"]:
            raise ValueError("retention order")
        answers.append(dict(id=item["id"], response=text))
    held = [
        r
        for r in forecasts
        if r["split"] in ("test_s26_303", "test_fall26", "live_2026_34")
    ]
    if len(held) != 773:
        raise ValueError("evaluation coverage")
    score = float(np.mean([np.argmax(r["p"]) == r["y"] for r in held]))
    summary = dict(
        score=score,
        panels=cz.summarize(forecasts),
        retention=retention.score(exam, answers),
        fit=fit,
        calibration="frozen" if frozen.exists() else "per-seed development",
        predictions=forecasts,
    )
    extra = list(it)
    if len(extra) == 256 and all(r["task"] == "contrast" for r, x in extra):
        margins = np.asarray([x for r, x in extra]).reshape(128, 2) @ [1, -1]
        summary["counterfactual_128"] = dict(
            training_pool=True,
            preferred=int((margins > 0).sum()),
            ties=int((margins == 0).sum()),
            mean_margin=float(margins.mean()),
        )
    elif len(extra) != 34 or any(r["task"] != "policy" for r, x in extra):
        raise ValueError("unexpected auxiliary requests")
    return summary
