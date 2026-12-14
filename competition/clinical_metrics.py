"""Clinical scoring functions from the frozen evaluation contract."""

import collections
import math
import random
from typing import Any


def macro_f1(y_true: list[int], y_pred: list[int], k: int = 2) -> float:
    f1s = []
    for c in range(k):
        tp = sum(1 for g, p in zip(y_true, y_pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(y_true, y_pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(y_true, y_pred) if g == c and p != c)
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2.0 * pr * rc / (pr + rc) if (pr + rc) else 0.0)
    return float(sum(f1s) / len(f1s))


def balanced_accuracy(y_true: list[int], y_pred: list[int], k: int = 2) -> float:
    recalls = []
    for c in range(k):
        n_pos = sum(1 for g in y_true if g == c)
        if n_pos == 0:
            continue
        tp = sum(1 for g, p in zip(y_true, y_pred) if g == c and p == c)
        recalls.append(tp / n_pos)
    return float(sum(recalls) / len(recalls)) if recalls else float("nan")


def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    return (
        float(sum(1 for g, p in zip(y_true, y_pred) if g == p) / len(y_true))
        if y_true
        else float("nan")
    )


def weighted_auroc(
    y_bin: list[int], scores: list[float], weights: list[float] | None = None
) -> float:
    """Exact tied-rank Mann-Whitney AUROC (matches clinical_scores.weighted_auc & score.roc_auc)."""
    w = [1.0] * len(y_bin) if weights is None else list(weights)
    ties: dict[float, list[float]] = {}
    for s, y, wi in zip(scores, y_bin, w):
        bins = ties.setdefault(float(s), [0.0, 0.0])
        bins[int(y)] += float(wi)
    wins = pos = neg = 0.0
    for _, (n_w, p_w) in sorted(ties.items()):
        wins += p_w * (neg + 0.5 * n_w)
        neg += n_w
        pos += p_w
    return float(wins / (pos * neg)) if (pos > 0 and neg > 0) else float("nan")


def pr_auc(y_bin: list[int], scores: list[float]) -> float:
    """Step-wise average precision matching clinical baselines/eval/eval/score.py."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    npos = sum(y_bin)
    if npos == 0:
        return float("nan")
    ap = prev_rec = 0.0
    for i in order:
        if y_bin[i] == 1:
            tp += 1
        else:
            fp += 1
        rec = tp / npos
        prec = tp / (tp + fp)
        ap += prec * (rec - prev_rec)
        prev_rec = rec
    return float(ap)


def cluster_bootstrap_ci(
    ncts: list[str],
    y_true: list[int],
    y_pred: list[int],
    stat_fn,
    B: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    by_nct: dict[str, list[int]] = collections.defaultdict(list)
    for i, nct in enumerate(ncts):
        by_nct[nct].append(i)
    trials = sorted(by_nct.keys())
    rng = random.Random(seed)
    vals = []
    for _ in range(B):
        idx = []
        for _ in range(len(trials)):
            idx.extend(by_nct[trials[rng.randrange(len(trials))]])
        g = [y_true[i] for i in idx]
        p = [y_pred[i] for i in idx]
        v = stat_fn(g, p)
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    if not vals:
        return float("nan"), float("nan")
    return float(vals[int(0.025 * len(vals))]), float(vals[int(0.975 * len(vals))])


def score_predictions(
    rows: list[dict[str, Any]],
    k: int = 2,
    bootstrap_B: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete clinical + Halo metrics on rows containing:
       {'nct': str, 'y': int, 'p': list[float] (len k)}.

    Note on binary convention:
      In panels.jsonl.gz / dev_s25 / live_2026_34:
        canonical option 0 (A) = "achieved statistically significant improvement" (positive class)
        canonical option 1 (B) = "did not achieve" (negative class)
      So y_pos = (1 if r['y'] == 0 else 0), p_pos = r['p'][0].
      Macro-F1, Balanced Accuracy, Accuracy, Brier, and Log-Loss are symmetric in class labels;
      AUROC(y_pos, p_pos) == AUROC(1-y_pos, 1-p_pos).
    """
    if not rows:
        return {"n": 0, "trials": 0}
    ncts = [r["nct"] for r in rows]
    counts = collections.Counter(ncts)
    w_ep = [1.0] * len(rows)
    w_tr = [1.0 / counts[n] for n in ncts]

    y_true = [int(r["y"]) for r in rows]
    y_pred = [int(max(range(k), key=lambda c: r["p"][c])) for r in rows]

    def brier_weighted(ws):
        tot = sum(ws)
        div = 2.0 if k == 2 else 1.0
        return float(
            sum(
                w
                * sum(
                    (r["p"][c] - (1.0 if r["y"] == c else 0.0)) ** 2 for c in range(k)
                )
                / div
                for r, w in zip(rows, ws)
            )
            / tot
        )

    def logloss_weighted(ws):
        tot = sum(ws)
        return float(
            sum(
                w * (-math.log(max(1e-6, min(1.0 - 1e-6, r["p"][r["y"]]))))
                for r, w in zip(rows, ws)
            )
            / tot
        )

    def auc_weighted(ws):
        if k == 2:
            y_pos = [1 if y == 0 else 0 for y in y_true]
            p_pos = [r["p"][0] for r in rows]
            return weighted_auroc(y_pos, p_pos, ws)
        aucs = [
            weighted_auroc(
                [1 if y == c else 0 for y in y_true], [r["p"][c] for r in rows], ws
            )
            for c in range(k)
        ]
        return (
            float(sum(aucs) / len(aucs))
            if all(not math.isnan(a) for a in aucs)
            else float("nan")
        )

    mf1 = macro_f1(y_true, y_pred, k=k)
    bacc = balanced_accuracy(y_true, y_pred, k=k)
    acc = accuracy(y_true, y_pred)
    mf1_ci = cluster_bootstrap_ci(
        ncts, y_true, y_pred, lambda g, p: macro_f1(g, p, k=k), B=bootstrap_B, seed=seed
    )
    bacc_ci = cluster_bootstrap_ci(
        ncts,
        y_true,
        y_pred,
        lambda g, p: balanced_accuracy(g, p, k=k),
        B=bootstrap_B,
        seed=seed,
    )

    out = {
        "n": len(rows),
        "trials": len(counts),
        "macro_f1": round(mf1, 6),
        "macro_f1_ci95_clustered": [round(mf1_ci[0], 6), round(mf1_ci[1], 6)],
        "balanced_accuracy": round(bacc, 6),
        "balanced_accuracy_ci95_clustered": [
            round(bacc_ci[0], 6),
            round(bacc_ci[1], 6),
        ],
        "accuracy": round(acc, 6),
        "auroc_endpoint": round(auc_weighted(w_ep), 6),
        "auroc_trial": round(auc_weighted(w_tr), 6),
        "brier_endpoint": round(brier_weighted(w_ep), 6),
        "brier_trial": round(brier_weighted(w_tr), 6),
        "logloss_endpoint": round(logloss_weighted(w_ep), 6),
        "logloss_trial": round(logloss_weighted(w_tr), 6),
    }
    if k == 2:
        y_pos = [1 if y == 0 else 0 for y in y_true]
        p_pos = [r["p"][0] for r in rows]
        out["pr_auc"] = round(pr_auc(y_pos, p_pos), 6)
        out["pos_rate"] = round(sum(y_pos) / len(y_pos), 6)
        out["pred_pos_rate"] = round(
            sum(1 for yp in y_pred if yp == 0) / len(y_pred), 6
        )
        out["mean_p_pos"] = round(sum(p_pos) / len(p_pos), 6)
    return out
