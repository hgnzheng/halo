"""Standalone stage runtime and Halo 1.3.0 worker bindings for clinical post-training.

Resolves bundled helper modules directly from ``competition/training/_vendor/`` with
no external host workspace paths, SQLite caches, or online service dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parent
PROMPT = "chronos_agent_v4_antiviolation_prompt.txt"
ROOT = Path(
    os.environ.get("TRAINING_DATA_DIR", VENDOR_DIR.parent / "data")
).resolve()


def set_root(path: Path | str) -> Path:
    """Update the active training data root used by runtime helpers."""
    global ROOT
    ROOT = Path(path).resolve()
    return ROOT


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(Path(p).read_bytes())


def rows(p):
    with Path(p).open("rb") as src:
        yield from map(json.loads, src)


def dependencies(root=None):
    """Ensure the bundled helper directory is on ``sys.path``."""
    vendor_str = str(VENDOR_DIR)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)
    if root is not None:
        root_str = str(Path(root).resolve())
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
    return VENDOR_DIR


def _resolve_prompt_text() -> str:
    for candidate in (ROOT / PROMPT, VENDOR_DIR / PROMPT):
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").replace("[[evidence_ledger]]", "<" + "evidence_ledger>")
    raise FileNotFoundError(f"Missing policy prompt file: {PROMPT}")


def anchors(protocol):
    """Use literal registration fields. Generic questions specify no individual comparator."""
    endpoint, time = re.search(
        r"^Target Endpoint \([^)]+\): (.*) \| Time Frame: (.+)$", protocol, re.MULTILINE
    ).groups()
    population = re.search(r"^Conditions: (.+)$", protocol, re.MULTILINE)[1]
    question = re.search(r"^A\) (.+)$", protocol, re.MULTILINE)[1]
    named = re.search(
        r"over the study arm (.+) with respect to this specific endpoint", question
    )
    comparison = named[1] if named else question
    return {
        "endpoint": endpoint.strip(),
        "time": time.strip(),
        "population": population.strip(),
        "comparator": comparison.strip(),
    }


def messages(protocol, command, system):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": command + "\n" + protocol},
    ]


def guarded(base):
    """Bind the host prompt after authenticating the original protocol with the registry."""
    dependencies()
    import statistical_ledger_validator as cv
    from chronos_halo_env import EnvironmentBase, Message, StepOutcome, encode
    from chronos_halo_env import sha as digest

    policy = _resolve_prompt_text()

    class Clinical(base):
        def __init__(self, **kw):
            need(kw.get("offline", True) is True, "offline retrieval only")
            super().__init__(**kw)
            from contextvars import ContextVar

            self.capture_for = ContextVar("capture_for")
            request = self.backend.request

            def capture(key, endpoint, arg):
                docs, status = request(key, endpoint, arg)
                for d in docs:
                    pages = self.capture_for.get().setdefault(d["url"], [])
                    text = d["title"] + "\n" + d["content"]
                    if text not in pages:
                        pages.append(text)
                return docs, status

            self.backend.request = capture

        def _tool(self, info, obj):
            token = self.capture_for.set(info.setdefault("_originals", {}))
            try:
                return super()._tool(info, obj)
            finally:
                self.capture_for.reset(token)

        def _reset_single(self, prompt, context=None):
            if isinstance(prompt, list):
                need(
                    len(prompt) == 2
                    and prompt[0] == {"role": "system", "content": policy}
                    and prompt[1]["role"] == "user",
                    "untrusted prompt framing",
                )
                prompt = prompt[1]["content"]
            t = super()._reset_single(prompt, context)
            t.messages.insert(0, Message.system(policy))
            t.info["_protocol"] = prompt
            t.info["_state"] = digest(encode([policy, t.messages[1].content]).encode())
            return t

        def observation_view(self, messages):
            view = EnvironmentBase.observation_view(self, messages)
            if len(view) > 4 and view[-1].role == "user":
                return [view[0], view[1], view[-2], view[-1]]
            return view

        def _extend(self, t):
            info = t.info
            msg = t.messages[-1]
            head, end, tail = msg.content.partition(cv.CLOSE)
            need(end and head.startswith(cv.OPEN), "unexpected ledger")
            state = cv.parse(head.removeprefix(cv.OPEN))
            source = info["_protocol"]
            originals = {"S0": source}
            spans = {"S0": []}
            for doc in state["sources"]:
                sid = "S" + str(doc["id"])
                texts = sorted(info["_originals"][doc["url"]])
                originals[sid] = "\n".join(texts)
                from frontier_grpo_objective import PATTERNS

                sentences = []
                for text in texts:
                    title, _, body = text.partition("\n")
                    sentences.append(title.strip())
                    for sentence in re.split(r"(?<=[.!?])\s+|\n", body):
                        if any(p.search(sentence) for p in PATTERNS.values()):
                            sentences.append(sentence.strip())
                spans[sid] = list(dict.fromkeys(s for s in sentences if cv.phrase(s)))
            tagged = cv.extend_ledger(state, anchors(source), originals, spans)
            info["_ledger"] = tagged
            msg.content = tagged + tail
            info["_state"] = digest(encode([info["_state"], msg.content]).encode())
            need(
                len(msg.content.encode()) <= self.ledger_bytes,
                "extended ledger overflow",
            )

        def _step_single(self, trajectory, action, context=None):
            result = super()._step_single(trajectory, action, context)
            info = trajectory.info
            try:
                if not result.done:
                    self._extend(trajectory)
                elif info.get("completed"):
                    need(info.get("_prior") is not None, "registry lookup required")
                    cv.validate(info["_ledger"], action)
            except (ValueError, KeyError, TypeError) as exc:
                info.update(completed=False, ledger_failure=str(exc))
                return StepOutcome(trajectory, 0.0, True, False, {})
            return result

    return Clinical


def selected(folder, key, cap=640):
    """Yield staged offline contrast pairs with shared prompts."""
    native = Path(folder) / "native" / key
    need(cap in (640, 800), "pair cap")
    count = 0
    seqs = iter(rows(native / "offline.jsonl"))
    for i, pair in enumerate(rows(native / "selected_pairs.jsonl")):
        count += 1
        need(pair["rank"] == count, "rank order")
        draws = [next(seqs), next(seqs)]
        counts = []
        for j, row in enumerate(draws):
            need(
                (row["id"], row["group_id"], row["draw"], row["group_size"])
                == (pair["id"], i, j, 2),
                "broken group",
            )
            counts.append(len(row["assistant_spans"]))
            need(counts[-1] == sum(pair["loss_masks"][j]), "action mask")
        rewards = pair["rewards"]
        need(
            pair["same_prompt"] and rewards[0] > rewards[1] + 1e-7,
            "nonpositive contrast",
        )
        if count > cap:
            continue
        yield {
            "seqs": draws,
            "rewards": rewards,
            "counts": counts,
            "curriculum_weight": pair["curriculum_weight"],
        }
    need(count == 800 and next(seqs, None) is None, "pair coverage")


def rollout_factory(config):
    """Install the same guarded clinical environment in worker processes."""
    return bind().local_environment()(**config)


@lru_cache(maxsize=1)
def bind():
    """Bind the bundled local trainer runner and offline contrast selector."""
    sys.dont_write_bytecode = True
    dependencies()
    import chronos_train as runner
    import ci_bridge

    if not getattr(runner, "_ci_bound", False):
        ci_bridge.install(runner)
    runner.offline_groups = selected
    local = runner.local_environment
    runner.local_environment = lambda: guarded(local())
    runner.local_factory = rollout_factory
    return runner


def apply_temperature(p, T):
    need(
        len(p) in (2, 3)
        and math.isfinite(T)
        and T > 0
        and all(0 <= x <= 1 for x in p)
        and abs(math.fsum(p) - 1) < 1e-7,
        "invalid distribution",
    )
    weights = [(x / max(p)) ** (1 / T) for x in p]
    result = [x / math.fsum(weights) for x in weights]
    need(result.index(max(result)) == list(p).index(max(p)), "argmax drift")
    return result
