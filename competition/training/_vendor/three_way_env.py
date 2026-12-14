"""A local single-turn probability task alongside the binary tool task."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path

MIX = "rollout_mix.jsonl"


def parse(text):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("repeated field")
        return dict(items)

    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != {"probabilities", "choice"}:
        raise ValueError("forecast fields")
    p = obj["probabilities"]
    if (
        not isinstance(p, list)
        or len(p) != 3
        or not all(type(x) in (float, int) and 0 <= x <= 1 for x in p)
    ):
        raise ValueError("probabilities")
    if abs(math.fsum(p) - 1) > 1e-8 or obj["choice"] != "ABC"[p.index(max(p))]:
        raise ValueError("simplex or decision")
    return p


def reward(p, y):
    if type(y) != int or y not in range(3):
        raise ValueError("class")
    return 1 - 0.5 * math.fsum((v - int(i == y)) ** 2 for i, v in enumerate(p))


@lru_cache(None)
def roster():
    root = Path(
        os.environ.get("TRAINING_DATA_DIR", Path(__file__).resolve().parent.parent / "data")
    ).resolve()
    mix_path = root / MIX
    if not mix_path.is_file():
        raise FileNotFoundError(f"Missing three-option rollout mix: {mix_path}")
    result = {}
    with mix_path.open("rb") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = r["endpoint_id"]
            if key.startswith("three-"):
                if key in result or r["answer"] not in range(3):
                    raise ValueError("invalid target")
                result[key] = r
    if not result:
        raise ValueError("missing three-option roster")
    return result


def extend(binary):
    from chronos_halo_env import (
        ENGINE_CUT_FINISH_REASONS,
        EnvironmentBase,
        EpisodeGrade,
        StepOutcome,
        require,
        sha,
        task_prompt,
    )

    class Mixed(binary):
        def _reset_single(self, prompt, context=None):
            ctx = context or {}
            key = ctx.get("endpoint_id", "")
            if not key.startswith("three-"):
                return super()._reset_single(prompt, context)
            row = roster().get(key)
            text = task_prompt(prompt)
            require(
                row
                and type(ctx.get("answer")) is int
                and ctx["answer"] == row["answer"]
                and ctx.get("as_of") == row["as_of"]
                and text == row["prompt"],
                "unregistered three-option task",
            )
            info = dict(
                three=True,
                endpoint_id=key,
                as_of=row["as_of"],
                chronos_turns=[],
                completed=False,
                _state=sha(text.encode()),
            )
            return self._init_trajectory(text, dict(ctx), extra_info=info)

        def _step_single(self, trajectory, action, context=None):
            info = trajectory.info
            if not info.get("three"):
                return super()._step_single(trajectory, action, context)
            m = trajectory.last_assistant_message()
            bad = (context or {}).get("finish_reason") in ENGINE_CUT_FINISH_REASONS or bool(m.tool_calls)
            bad = bad or len(m.prompt_token_ids or []) + len(m.token_ids or []) > self.max_length
            if self.require_capture:
                bad = bad or not (
                    m.token_ids
                    and m.prompt_token_ids
                    and m.token_logprobs
                    and len(m.token_ids) == len(m.token_logprobs)
                    and all(math.isfinite(x) and x <= 1e-5 for x in m.token_logprobs)
                )
            try:
                p = parse(action)
            except (ValueError, TypeError, RecursionError):
                bad = True
            if not bad:
                info.update(completed=True, probabilities=p)
                info["chronos_turns"].append((info["_state"], 0.0))
            return StepOutcome(trajectory, 0.0, True, bool(bad), {})

        def _grade_episode(self, trajectory, context=None):
            info = trajectory.info
            if not info.get("three"):
                return super()._grade_episode(trajectory, context)
            if trajectory.truncated or not info["completed"]:
                return self._invalid_grade(trajectory, "invalid three-option response")
            y = roster()[info["endpoint_id"]]["answer"]
            return EpisodeGrade(reward(info["probabilities"], y), {"evidence": 0.0, "local_policy": 0.0})

        def rollout_metrics(self, trajectory):
            info = trajectory.info
            if not info.get("three"):
                return super().rollout_metrics(trajectory)
            stats = EnvironmentBase.rollout_metrics(self, trajectory)
            if info["completed"]:
                p = info["probabilities"]
                y = roster()[info["endpoint_id"]]["answer"]
                stats["outcome/three_brier"] = 2 * (1 - reward(p, y))
                stats["outcome/solve_rate"] = float(p.index(max(p)) == y)
            return stats

    return Mixed
