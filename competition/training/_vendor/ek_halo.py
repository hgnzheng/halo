"""Rollout context builder for multi-turn clinical forecasting stages."""

from __future__ import annotations

import json
import os
from pathlib import Path


def _need(cond, msg):
    if not cond:
        raise ValueError(msg)


def _lines(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _resolve_online_jsonl() -> Path:
    kit = Path(os.environ.get("TRAINING_KIT_DIR", Path(__file__).resolve().parent.parent))
    data_dir = Path(os.environ.get("TRAINING_DATA_DIR", kit / "data"))
    for candidate in (kit / "online.jsonl", data_dir / "rollout_train.jsonl", data_dir / "online.jsonl"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Missing online rollout prompts (expected online.jsonl or rollout_train.jsonl under TRAINING_DATA_DIR)"
    )


def contexts():
    """Freeze the same dated tool observations for each of four on-policy final draws."""
    import chronos_halo_env as ar
    import phase2_runtime as dq
    import statistical_ledger_validator as cv

    env = dq.guarded(ar.ChronosRewindEnvironment)(
        offline=True, max_turns=3, ledger_bytes=18000
    )
    env.verify_backend()
    for r in _lines(_resolve_online_jsonl()):
        ctx = {k: r[k] for k in ("endpoint_id", "as_of", "answer")}
        t = env._reset_single(r["prompt"], ctx)
        if "messages" in r:
            _need(
                [dict(role=m.role, content=m.content) for m in t.messages] == r["messages"],
                "prompt mismatch",
            )
        trg = ar.roster()["targets"][r["endpoint_id"]]
        q = " ".join([*trg["drugs"][:2], *trg["indication"][:1]])[:260] or "prior evidence"
        for name, args in [
            ("query_registry_prior", {}),
            ("search_clinical_web", dict(query=q, max_results=1)),
        ]:
            action = json.dumps(dict(tool=name, args=args), ensure_ascii=False)
            t.add_message(ar.Message.assistant(action))
            step = env._step_single(t, action)
            _need(
                not step.done,
                "incomplete tool step " + str(t.info.get("ledger_failure")),
            )
        ledger = t.info["_ledger"]
        state = cv.parse(ledger.removeprefix(cv.OPEN).removesuffix(cv.CLOSE))
        _need(
            state["turns_left"] == 1
            and state["as_of"] == r["as_of"]
            and state["prior"] is not None,
            "unbound ledger",
        )
        prompt = [
            dict(role=m.role, content=m.content)
            for m in env.observation_view(t.messages)
        ]
        design = cv.target_line(state)
        yield dict(
            messages=prompt,
            ledger=ledger,
            design=design,
            sources=len(state["sources"]),
            evidence=[
                "Evidence " + span + " [" + sid + "]"
                for sid, spans in state["spans"].items()
                if sid != "S0"
                for span in spans
                if len(span) < 280
            ],
            task="rollout",
            seed=42,
            **ctx,
        )
