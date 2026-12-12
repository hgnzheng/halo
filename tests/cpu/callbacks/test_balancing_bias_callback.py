#!/usr/bin/env python
""":class:`BalancingBiasCallback`: zero-load warning, summary gate, lazy counter.
All-zero counters make the DeepSeek-V3 sign update ``sign(0-0)=0``, a silent no-op every step."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import halo.callbacks.balancing as balancing
from halo.callbacks.balancing import BalancingBiasCallback


class _Router(torch.nn.Module):
    def __init__(self, counts=None, num_experts=4):
        super().__init__()
        self.register_buffer("balancing_biases", torch.zeros(num_experts))
        self.expert_load_counter = None if counts is None else torch.tensor(counts, dtype=torch.float32)


class _Model(torch.nn.Module):
    def __init__(self, routers):
        super().__init__()
        self.routers = torch.nn.ModuleList(routers)


def _capture_warnings(fn):
    calls: list[str] = []
    orig = balancing.logger.warning
    balancing.logger.warning = lambda msg, *a, **k: calls.append(str(msg))
    try:
        fn()
    finally:
        balancing.logger.warning = orig
    return calls


def _step(callback, model):
    callback.on_step_end(args=None, state=SimpleNamespace(global_step=1), control=None, model=model)


def test_warns_once_on_all_zero_counters_at_first_update():
    model = _Model([_Router(counts=[0, 0, 0, 0])])
    callback = BalancingBiasCallback()
    warnings = _capture_warnings(lambda: _step(callback, model))
    assert any("ZERO" in w for w in warnings), f"no zero-counter warning emitted: {warnings}"
    assert torch.equal(model.routers[0].balancing_biases, torch.zeros(4))
    model.routers[0].expert_load_counter = torch.zeros(4)
    warnings2 = _capture_warnings(lambda: _step(callback, model))
    assert not any("ZERO" in w for w in warnings2), f"zero-counter warning repeated: {warnings2}"


def test_no_warning_with_real_load_and_bias_moves():
    model = _Model([_Router(counts=[10, 0, 0, 0])])
    callback = BalancingBiasCallback(update_rate=1e-3)
    warnings = _capture_warnings(lambda: _step(callback, model))
    assert not any("ZERO" in w for w in warnings), f"spurious zero-counter warning: {warnings}"
    biases = model.routers[0].balancing_biases
    assert biases[0] < 0 < biases[1], "sign update did not move the biases toward balance"


def test_metric_summary_derives_on_the_first_step_and_every_nth():
    """Slot 0 carries the lowest load, so each update raises its bias by one ``update_rate`` step."""
    model = _Model([_Router(counts=[1, 2, 3, 4])])
    callback = BalancingBiasCallback(log_every_n_steps=3)
    derived, slot0_bias = [], []
    for step in range(1, 8):
        model.routers[0].expert_load_counter = torch.tensor([1.0, 2.0, 3.0, 4.0])
        callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None, model=model)
        slot0_bias.append(model.routers[0].balancing_biases[0].item())
        logs: dict = {}
        callback.on_log(args=None, state=None, control=None, logs=logs)
        if "moe/load_cv" in logs:
            derived.append(step)
    assert derived == [1, 3, 6]
    assert slot0_bias == pytest.approx([1e-3 * k for k in range(1, 8)])


def test_missing_counter_is_created_at_the_bias_width():
    router = _Router(counts=None, num_experts=5)
    _step(BalancingBiasCallback(), _Model([router]))
    assert router.expert_load_counter.dtype == torch.float32
    assert torch.equal(router.expert_load_counter, torch.zeros(5))
    assert torch.equal(router.balancing_biases, torch.zeros(5))


@pytest.mark.parametrize("exclude_last_slot", [False, True])
def test_batched_update_and_checkpoint_match_per_router_update(monkeypatch, exclude_last_slot):
    monkeypatch.setattr(balancing, "get_global_world_size", lambda: 2)
    monkeypatch.setattr(balancing.dist, "all_reduce", lambda tensor, **kwargs: tensor.mul_(2))
    callbacks = [
        BalancingBiasCallback(exclude_last_slot=exclude_last_slot, log_every_n_steps=3, top_k=2) for _ in range(2)
    ]
    models = [_Model([_Router() for _ in range(40)]) for _ in callbacks]
    counts = torch.arange(160, dtype=torch.float32).reshape(40, 4).remainder_(13)
    counts[0, :2] = torch.tensor([2**24, 1.5])
    expected_totals = torch.zeros_like(counts, dtype=torch.int64)
    for step in range(1, 6):
        step_counts = counts.roll(step, dims=1)
        expected_totals += step_counts.round().long()
        logged = []
        for batched, callback, model in zip([False, True], callbacks, models, strict=True):
            monkeypatch.setenv("HALO_OPT_BATCHED_BALANCING_BIAS", str(int(batched)))
            for router, row in zip(model.routers, step_counts, strict=True):
                router.expert_load_counter = row.clone()
            with (
                patch.object(torch, "_foreach_add_", wraps=torch._foreach_add_) as foreach_add,
                patch.object(torch, "_foreach_zero_", wraps=torch._foreach_zero_) as foreach_zero,
            ):
                callback.on_step_end(args=None, state=SimpleNamespace(global_step=step), control=None, model=model)
            assert foreach_add.call_count == foreach_zero.call_count == int(batched)
            logs = {}
            callback.on_log(args=None, state=None, control=None, logs=logs)
            logged.append(logs)
            for router in model.routers:
                assert torch.equal(router.expert_load_counter, torch.zeros(4))
                if exclude_last_slot:
                    assert router.balancing_biases[-1] == -1.0
        assert logged[0] == logged[1]
        for reference, batched in zip(models[0].state_dict().values(), models[1].state_dict().values(), strict=True):
            torch.testing.assert_close(batched, reference, rtol=0, atol=0)

    before_resume = callbacks[0].run_counts_record(5, token_replicas=1)
    assert callbacks[1].run_counts_record(5, token_replicas=1) == before_resume
    assert before_resume["counts"] == expected_totals.tolist()
    assert callbacks[1]._run_counts.dtype == torch.int64
    assert callbacks[1]._run_counts.shape == (40, 4)

    resumed = BalancingBiasCallback(exclude_last_slot=exclude_last_slot, log_every_n_steps=3, top_k=2)
    resumed.restore_run_counts(before_resume)
    resumed_model = _Model([_Router() for _ in range(40)])
    resumed_model.load_state_dict(models[1].state_dict())
    for router in resumed_model.routers:
        router.expert_load_counter = torch.ones(4)
    resumed.on_step_end(args=None, state=SimpleNamespace(global_step=6), control=None, model=resumed_model)
    assert resumed.run_counts_record(6, token_replicas=1) == {
        **before_resume,
        "last_step": 6,
        "counts": (expected_totals + 1).tolist(),
    }
    for reference, actual in zip(models[1].state_dict().values(), resumed_model.state_dict().values(), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_batched_update_caches_router_order_per_attached_model(monkeypatch):
    monkeypatch.delenv("HALO_OPT_BATCHED_BALANCING_BIAS", raising=False)
    callback = BalancingBiasCallback()
    first = _Model([_Router([2, 0, 0, 0]), _Router([0, 3, 0, 0])])
    second = _Model([_Router([0, 0, 4, 0]), _Router([0, 0, 0, 5])])
    with patch.object(balancing, "iter_balancing_routers", wraps=balancing.iter_balancing_routers) as discover:
        callback.on_train_begin(args=None, state=None, control=None, model=first)
        _step(callback, first)
        _step(callback, first)
        assert discover.call_count == 1
        callback.on_train_begin(args=None, state=None, control=None, model=second)
        _step(callback, second)
        assert discover.call_count == 2
    assert callback.run_counts_record(1, token_replicas=1)["counts"] == [[2, 0, 4, 0], [0, 3, 0, 5]]
    assert [router.balancing_biases.argmin().item() for router in first.routers] == [0, 1]
    assert [router.balancing_biases.argmin().item() for router in second.routers] == [2, 3]


def test_batched_update_refreshes_routers_when_a_new_train_starts():
    callback = BalancingBiasCallback()
    first = _Router([2, 0, 0, 0])
    model = _Model([first])
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    _step(callback, model)

    second = _Router([0, 3, 0, 0])
    model.routers[0] = second
    callback.on_train_begin(args=None, state=None, control=None, model=model)
    _step(callback, model)
    assert first.balancing_biases.argmin() == 0
    assert second.balancing_biases.argmin() == 1
    assert callback.run_counts_record(1, token_replicas=1)["counts"] == [[2, 3, 0, 0]]


@pytest.mark.parametrize("incompatible", ["mixed_dtype", "shared_storage"])
def test_batched_update_preserves_scalar_order_on_incompatible_buffers(monkeypatch, incompatible):
    models = []
    for _ in range(2):
        first, second = _Router([3, 1, 4, 2]), _Router([1, 4, 2, 3])
        if incompatible == "mixed_dtype":
            first.balancing_biases = first.balancing_biases.bfloat16()
        else:
            first.balancing_biases = second.expert_load_counter
        models.append(_Model([first, second]))

    for batched, model in zip([False, True], models, strict=True):
        monkeypatch.setenv("HALO_OPT_BATCHED_BALANCING_BIAS", str(int(batched)))
        with (
            patch.object(torch, "_foreach_add_", wraps=torch._foreach_add_) as foreach_add,
            patch.object(torch, "_foreach_zero_", wraps=torch._foreach_zero_) as foreach_zero,
        ):
            _step(BalancingBiasCallback(), model)
        foreach_add.assert_not_called()
        foreach_zero.assert_not_called()
    for reference, actual in zip(models[0].state_dict().values(), models[1].state_dict().values(), strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
