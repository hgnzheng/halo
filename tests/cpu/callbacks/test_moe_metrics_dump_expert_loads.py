#!/usr/bin/env python
"""Opt-in diagnostic expert-load dump (HALO_OPT_GPTOSS_DUMP_EXPERT_LOADS) writes rank-0 JSONL counts for steps 1-25."""

import json
from types import SimpleNamespace

import pytest
import torch

from halo.callbacks import moe_metrics
from halo.callbacks.moe_metrics import MoEMetricsCallback


def _step_callback(callback: MoEMetricsCallback, step: int, counts: list[list[float]]) -> None:
    callback._counters = [torch.tensor(row, dtype=torch.float32) for row in counts]
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None)


def test_dump_expert_loads_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("HALO_OPT_GPTOSS_DUMP_EXPERT_LOADS", raising=False)
    monkeypatch.setattr(moe_metrics, "get_global_world_size", lambda: 1)
    monkeypatch.setattr(moe_metrics, "is_global_main_process", lambda: True)

    cb = MoEMetricsCallback(topk=2)
    _step_callback(cb, 1, [[3.0, 1.0, 0.0, 4.0], [2.0, 2.0, 2.0, 2.0]])
    assert "moe/load_cv" in cb._pending
    assert list(tmp_path.iterdir()) == []


def test_dump_expert_loads_writes_steps_1_to_25_on_rank0_only(monkeypatch, tmp_path):
    dump_file = tmp_path / "diag" / "loads.jsonl"
    monkeypatch.setenv("HALO_OPT_GPTOSS_DUMP_EXPERT_LOADS", str(dump_file))
    monkeypatch.setattr(moe_metrics, "get_global_world_size", lambda: 1)

    # Non-main rank must write nothing.
    monkeypatch.setattr(moe_metrics, "is_global_main_process", lambda: False)
    cb_worker = MoEMetricsCallback(topk=2)
    _step_callback(cb_worker, 1, [[5.0, 3.0, 1.0, 0.0]])
    assert not dump_file.exists()

    # Main rank writes steps 1 and 25, and skips step 26.
    monkeypatch.setattr(moe_metrics, "is_global_main_process", lambda: True)
    cb_main = MoEMetricsCallback(topk=2)
    _step_callback(cb_main, 1, [[5.0, 3.0, 1.0, 0.0], [2.0, 2.0, 2.0, 2.0]])
    _step_callback(cb_main, 25, [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
    _step_callback(cb_main, 26, [[9.0, 9.0, 9.0, 9.0], [9.0, 9.0, 9.0, 9.0]])

    lines = [json.loads(line) for line in dump_file.read_text(encoding="utf-8").splitlines()]
    assert lines == [
        {"step": 1, "num_layers": 2, "num_experts": 4, "counts": [[5, 3, 1, 0], [2, 2, 2, 2]]},
        {"step": 25, "num_layers": 2, "num_experts": 4, "counts": [[1, 2, 3, 4], [4, 3, 2, 1]]},
    ]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
