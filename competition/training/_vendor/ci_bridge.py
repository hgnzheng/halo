"""Trainer hooks for per-row assistant loss averaging and three-option proper scoring."""

from __future__ import annotations

import math
from functools import wraps


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def proper(p, y, noise=0.01):
    """Normalized strictly proper multi-class reward in [0, 1]."""
    k = len(p)
    need(
        k in (2, 3)
        and type(y) is int
        and 0 <= y < k
        and all(type(v) in (int, float) and 0 <= v <= 1 for v in p)
        and abs(math.fsum(p) - 1.0) < 1e-6,
        "invalid probability vector",
    )
    brier = 1.0 - 0.5 * math.fsum((v - int(i == y)) ** 2 for i, v in enumerate(p))
    hit = p[y]
    q = noise + (1.0 - 2.0 * noise) * hit
    low = (1.0 - noise) * math.log(noise) + noise * math.log(1.0 - noise)
    span = (1.0 - 2.0 * noise) * math.log((1.0 - noise) / noise)
    bounded = ((1.0 - noise) * math.log(q) + noise * math.log(1.0 - q) - low) / span
    return 0.5 * (brier + max(0.0, min(1.0, bounded)))


def install(trainer):
    """Attach per-row loss normalization and three-option proper scoring to a runner."""
    import three_way_env

    need(not getattr(trainer, "_ci_bound", False), "already bound")
    trainer._ci_bound = True
    bind = trainer.bind_sft

    def bind_rows(script, folder, key):
        bind(script, folder, key)
        cls = script.DistributedSFTTrainer
        original = cls.__init__

        @wraps(original)
        def init(self, *args, **kw):
            original(self, *args, **kw)
            self.model_accepts_loss_kwargs = False

        cls.__init__ = init

    trainer.bind_sft = bind_rows
    extend = three_way_env.extend

    def mixed(binary):
        class Mixed(extend(binary)):
            def _grade_episode(self, trajectory, context=None):
                grade = super()._grade_episode(trajectory, context)
                info = trajectory.info
                if (
                    not info.get("three")
                    or trajectory.truncated
                    or trajectory.episode_invalid
                    or not info.get("completed")
                ):
                    return grade
                y = three_way_env.roster()[info["endpoint_id"]]["answer"]
                return type(grade)(proper(info["probabilities"], y), grade.shaping)

        return Mixed

    three_way_env.extend = mixed


def menu_examples(batch):
    """Convert captured menu paths to unstandardized, centered examples."""
    examples = []
    need(len(batch) == 4, "menu prompt batch")
    for g in batch:
        scores = g["rewards"]
        need(
            len(scores) == len(g["paths"]) == 3
            and all(math.isfinite(s) and 0 <= s <= 1 for s in scores),
            "draws",
        )
        if max(scores) - min(scores) <= 1e-7:
            continue
        for path, r in zip(g["paths"], scores, strict=True):
            need(
                0 < len(path["old"]) == len(path["spans"]) == len(path["allowed"]) <= 10,
                "action count",
            )
            for (start, end), allowed, lp in zip(
                path["spans"], path["allowed"], path["old"], strict=True
            ):
                need(
                    end == start + 1
                    and 0 < start < len(path["ids"])
                    and path["ids"][start] in allowed
                    and math.isfinite(float(lp))
                    and float(lp) <= 1e-5,
                    "invalid sampled action",
                )
            examples.append((path, r - math.fsum(scores) / 3))
    return examples
