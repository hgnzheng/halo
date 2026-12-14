from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import date
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

DEV = "dev_s25"
MODES = ("standard", "antithetic", "evidence-gated-antithetic")
PARSERS = {
    "ft-meta": "muse_glimmer",
    "ft-gemma": "gemma4",
    "ft-nemotron": "nemotron_v3",
}
INK = "ft-inkling"
SEEDS = (0, 1, 2)
ABC = "ABC"
METRICS = ("auroc", "brier", "log_loss", "macro_f1", "balanced_accuracy")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def encode(x):
    return json.dumps(
        x, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).encode()


def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), "duplicate JSON field")
    return d


def records(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf8"
    ) as stream:
        if path.name.removesuffix(".gz").endswith(".json"):
            rows = json.load(stream, object_pairs_hook=unique)
        else:
            rows = [
                json.loads(line, object_pairs_hook=unique)
                for line in stream
                if line.strip()
            ]
    check(
        isinstance(rows, list) and all(type(r) is dict for r in rows),
        "expected an array of objects",
    )
    return rows


def permutations(k):
    """Displayed position -> canonical index. Only cyclic rotations for k=3."""
    check(k in (2, 3), "expected two or three options")
    return tuple(tuple((j + i) % k for j in range(k)) for i in range(k))


def simplex(p):
    p = np.asarray(p, dtype=float)
    check(
        p.ndim >= 1
        and p.shape[-1] in (2, 3)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.allclose(p.sum(-1), 1, rtol=0, atol=1e-10),
        "invalid probability vector",
    )
    return p


def orient(displayed, orders):
    """Map displayed probabilities back to the same outcomes for every view."""
    p = simplex(displayed)
    a = np.asarray(orders)
    check(
        p.ndim in (2, 3)
        and a.shape == p.shape[-2:]
        and a.dtype.kind in "iu"
        and (np.sort(a, axis=-1) == np.arange(p.shape[-1])).all(),
        "invalid option order",
    )
    return np.take_along_axis(p, np.broadcast_to(a.argsort(-1), p.shape), -1)


def pool(displayed, orders=None):
    """Average exactly one complete orbit. Accept a single item or a batch."""
    expected = permutations(simplex(displayed).shape[-1])
    orders = expected if orders is None else orders
    p = orient(displayed, orders)
    check(
        sorted(map(tuple, orders)) == list(expected), "incomplete or repeated rotation"
    )
    # Fixed summation order also protects the evidence threshold at exact ties.
    return np.sort(p, axis=-2).mean(-2)


def diagnostic(views):
    """Average pairwise winner disagreement and mean absolute per-option gap.
    Input shape [endpoints, views, options] in canonical order.
    """
    v = simplex(views)
    check(v.ndim == 3 and len(v) > 0 and v.shape[1] >= 2, "need paired views")
    i, j = np.array(list(combinations(range(v.shape[1]), 2))).T
    return {
        "pairs": int(len(i) * len(v)),
        "flip_rate": float((v[:, i].argmax(-1) != v[:, j].argmax(-1)).mean()),
        "mean_abs_asymmetry": float(abs(v[:, i] - v[:, j]).mean()),
    }


def softmax(z):
    q = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return q / q.sum(-1, keepdims=True)


def temperature_only(p, T):
    p = simplex(p)
    check(np.isscalar(T) and np.isfinite(T) and T > 0, "invalid temperature")
    if T == 1:
        return p.copy()
    with np.errstate(divide="ignore"):
        q = softmax(np.log(p) / T)
    check(np.array_equal(q.argmax(-1), p.argmax(-1)), "temperature changed the winner")
    return simplex(q)


def fit_temperature(dev, p):
    """Minimize trial-weighted negative log likelihood in inverse temperature."""
    p = simplex(p)
    check(
        p.ndim == 2
        and (p > 0).all()
        and len(dev) == len(p) > 0
        and len({r["id"] for r in dev}) == len(dev)
        and all(
            r["split"] == DEV
            and r["k"] == p.shape[1]
            and type(r["y"]) is int
            and r["y"] in range(r["k"])
            for r in dev
        ),
        "expected positive, matched dev_s25 forecasts only",
    )
    groups = Counter(r["group"] for r in dev)
    w = np.array([1 / groups[r["group"]] for r in dev]) / len(groups)
    z = np.log(p)
    target = z[np.arange(len(p)), [r["y"] for r in dev]]
    if not np.ptp(z, axis=1).any():
        return 1.0
    lo, hi = 0.05, 4.0
    for _ in range(60):
        a = (lo + hi) / 2
        if w @ ((softmax(a * z) * z).sum(1) - target) > 0:
            hi = a
        else:
            lo = a
    return 2 / (lo + hi)


def calibrator(dev, p):
    """Return deployment T and out-of-fold probabilities. Never mix split types."""
    T = fit_temperature(dev, p)
    groups = {}
    for r in dev:
        f = r["fold"]
        check(
            type(f) is int and f in range(5) and groups.setdefault(r["group"], f) == f,
            "invalid trial fold",
        )
    folds = np.array([r["fold"] for r in dev])
    q = np.empty_like(p, dtype=float)
    excluded = {}
    for f in sorted(set(groups.values())):
        keep = folds != f
        fit = [r for r in dev if r["fold"] != f]
        excluded[str(f)] = fit_temperature(fit, np.asarray(p)[keep])
        q[~keep] = temperature_only(np.asarray(p)[~keep], excluded[str(f)])
    return {
        "fit_split": DEV,
        "T": T,
        "b": 0,
        "excluded_T": excluded,
        "n": len(dev),
        "trials": len(groups),
    }, q


class Scores:
    """Endpoint scores, with common whole-trial draws for all methods in a panel."""

    def __init__(self, rows, B=0, seed=2026):
        self.y = y = np.array([r["y"] for r in rows])
        self.k = k = rows[0]["k"]
        check(
            all(r["k"] == k and r["y"] in range(k) for r in rows), "mixed outcome space"
        )
        ids, g = np.unique([r["group"] for r in rows], return_inverse=True)
        self.g = g.ravel()
        n = len(ids)
        w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=B)
        self.weights = np.column_stack([np.ones(n), w.T])
        self.n = self.total(np.ones(len(y)))
        self.support = np.array([self.total(y == i) for i in range(k)])

    def total(self, values):
        return (
            np.bincount(self.g, weights=values, minlength=len(self.weights))
            @ self.weights
        )

    def auc(self, p, i):
        pos = self.y == i
        a, b = p[pos, i, None], p[~pos, i]
        wins = (a > b) + 0.5 * (a == b)
        n = len(self.weights)
        index = self.g[pos, None] * n + self.g[~pos]
        kernel = np.bincount(
            index.ravel(), weights=wins.ravel(), minlength=n * n
        ).reshape(n, n)
        den = self.support[i] * (self.n - self.support[i])
        with np.errstate(invalid="ignore"):
            return ((kernel @ self.weights) * self.weights).sum(0) / den

    def draws(self, p, *, archived_float32=False):
        if archived_float32:
            # Keep the original rounding for tie-sensitive historical ranks.
            p = np.asarray(p, dtype=float)
            check(
                (p >= 0).all()
                and (p <= 1).all()
                and np.allclose(p.sum(-1), 1, rtol=0, atol=2e-7),
                "invalid archive",
            )
        else:
            p = simplex(p)
        y, k = self.y, self.k
        check(p.shape == (len(y), k), "unaligned forecasts")
        pred = p.argmax(1)
        auc = np.mean([self.auc(p, c) for c in range(1 if k == 2 else k)], axis=0)
        brier = self.total(((p - np.eye(k)[y]) ** 2).sum(1)) / (
            self.n * (2 if k == 2 else 1)
        )
        loss = (
            self.total(-np.log(np.clip(p[np.arange(len(p)), y], 1e-6, 1 - 1e-6)))
            / self.n
        )
        guess = np.array([self.total(pred == i) for i in range(k)])
        hits = np.array([self.total((pred == i) & (y == i)) for i in range(k)])
        f1 = (2 * hits / np.maximum(1, self.support + guess)).mean(0)
        recall = (hits / np.maximum(1, self.support)).sum(0) / (self.support > 0).sum(0)
        return np.array([auc, brier, loss, f1, recall])

    def point(self, p):
        return {
            k: float(v) if np.isfinite(v) else None
            for k, v in zip(METRICS, self.draws(p)[:, 0])
        }


def summarize(predictions):
    by = defaultdict(list)
    for r in predictions:
        by[r["split"] + "/" + str(r["k"])].append(r)
    out = {}
    for name, group in by.items():
        scorer = Scores(group)
        item = {
            "n": len(group),
            "trials": len(scorer.weights),
            "raw": scorer.point([r["raw"] for r in group]),
            "calibrated": scorer.point([r["p"] for r in group]),
            "revised": sum(r["used_evidence"] for r in group),
        }
        item["first_diagnostic"] = item["diagnostic"] = None
        if len(group[0]["first"]) > 1:
            orders = permutations(scorer.k)
            item["first_diagnostic"] = diagnostic(
                orient([r["first"] for r in group], orders)
            )
            item["diagnostic"] = diagnostic(
                orient([r["second"] or r["first"] for r in group], orders)
            )
        out[name] = item
    return out


