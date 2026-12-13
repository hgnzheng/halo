#!/usr/bin/env python
"""The router hook's overlapped all-reduce leaves every gradient bit for bit as the hook that waits for its collective
does, on a real 8-rank gloo group: one accumulation, several before a settle, a gradient discarded in flight, and the
values an add could change (signed zeros, infinities)."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import halo.distributed.grad_reduce as grad_reduce
from halo.distributed.expert_parallel.moe_layer.grad_sync import build_dp_average_grad_hook
from halo.distributed.grad_reduce import settle_overlapped_grads
from tests.common.gloo import run_gloo_ranks

WORLD_SIZE = 8
SHAPES = ((48, 33), (7,), (16, 5, 3))
# Backward passes a parameter takes before anything settles: the last two re-enter a gradient still in flight.
ACCUMULATIONS = (1, 2, 3)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


def _weights(rank: int, dtype: torch.dtype, passes: int) -> list[list[torch.Tensor]]:
    generator = torch.manual_seed(7000 + rank)
    weights = []
    for _ in range(passes):
        per_param = []
        for shape in SHAPES:
            weight = torch.randn(shape, generator=generator).to(dtype)
            flat = weight.view(-1)
            # The same slots on every rank, so a sum of signed zeros and an infinite one reach the write-back.
            flat[0], flat[1], flat[2] = 0.0, -0.0, float("inf")
            per_param.append(weight)
        weights.append(per_param)
    return weights


def _train(
    rank: int, dtype: torch.dtype, fp32: bool, overlapped: bool, passes: int, discard: bool
) -> list[torch.Tensor]:
    config = SimpleNamespace(
        stage_world_size=WORLD_SIZE, dp_scope_group=None, fp32_grad_reduce=fp32, overlaps_backward_grad_sync=overlapped
    )
    hook = build_dp_average_grad_hook(config)
    params = [nn.Parameter(torch.ones(shape, dtype=dtype)) for shape in SHAPES]
    for param in params:
        param.register_post_accumulate_grad_hook(hook)
    weights = _weights(rank, dtype, passes + 1)
    if discard:
        # A backward whose gradients are dropped before any settle must leave nothing behind for the next one.
        sum((param * weight).sum() for param, weight in zip(params, weights[passes], strict=True)).backward()
        for param in params:
            param.grad = None
    for step in range(passes):
        sum((param * weight).sum() for param, weight in zip(params, weights[step], strict=True)).backward()
    settle_overlapped_grads()
    assert not grad_reduce._overlapped
    return [param.grad for param in params]


def _worker(rank: int, tmp: str) -> None:
    failures = []
    probe = nn.Parameter(torch.ones(3))
    probe.grad = torch.zeros(3)
    if probe.grad is not probe.grad:
        failures.append("a parameter's gradient is not one object across reads")
    if _bits(torch.zeros(4, dtype=torch.bfloat16).fill_(-0.0)).ne(-32768).any():
        failures.append("fill_(-0.0) lost the sign")
    default_cap = grad_reduce.BUCKET_MAX_BYTES
    # One byte keeps a single reduction in flight; the default keeps them all until the settle.
    for cap in (default_cap, 1):
        grad_reduce.BUCKET_MAX_BYTES = cap
        for dtype in (torch.bfloat16, torch.float32):
            for fp32 in (False, True):
                for passes in ACCUMULATIONS:
                    for discard in (False, True):
                        reference = _train(rank, dtype, fp32, False, passes, discard)
                        overlapped = _train(rank, dtype, fp32, True, passes, discard)
                        for index, (want, got) in enumerate(zip(reference, overlapped, strict=True)):
                            if got.dtype != want.dtype or not torch.equal(_bits(want), _bits(got)):
                                failures.append(
                                    f"cap={cap} {dtype} fp32={fp32} passes={passes} discard={discard} param[{index}]"
                                )
    grad_reduce.BUCKET_MAX_BYTES = default_cap
    with open(f"{tmp}.{rank}", "w") as fh:
        fh.write("PASS" if not failures else "FAIL: " + "; ".join(failures))


def test_overlapped_hook_matches_the_waiting_hook_bit_for_bit(tmp_path):
    out = str(tmp_path / "result")
    run_gloo_ranks(_worker, WORLD_SIZE, out)
    for rank in range(WORLD_SIZE):
        with open(f"{out}.{rank}") as fh:
            result = fh.read()
        assert result == "PASS", f"rank {rank}: {result}"


def test_a_double_backward_keeps_the_waiting_reduction(monkeypatch):
    """With grad mode on, autograd replaces the gradient at each accumulation, so the hook must not leave one in
    flight."""
    calls = []
    monkeypatch.setattr(grad_reduce, "reduce_grad", lambda grad, **kwargs: calls.append(kwargs))
    param = nn.Parameter(torch.ones(4))
    param.grad = torch.ones(4)
    with torch.enable_grad():
        grad_reduce.reduce_grad_overlapped(param, divisor=2)
    assert len(calls) == 1 and not grad_reduce._overlapped


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
