#!/usr/bin/env python
"""Compare checkpoint permutation replay with a fresh counting sort under Triton's CPU interpreter."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.moe_route_sort import _counting_sort
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope, scoped_checkpoint_func
from tests.common.ep_reference import GroupedSortLayer
from tests.common.repo import probe_findings

_MARKER = "SORT_REPLAY_FAILURES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.parallelism.test_ep_checkpoint_sort_replay import check_sort_replay
check_sort_replay()
print("SORT_REPLAY_FAILURES:")
"""


def check_sort_replay() -> None:
    owner = GroupedSortLayer(ep_size=2, experts_per_rank=4)
    layouts = (
        torch.tensor([[0, 3, 2], [-1, 0, -1], [3, -1, -1]]),
        torch.tensor([[3, 2, -1], [0, -1, 3], [-1, 0, -1]]),
    )
    counts = (2, 0, 1, 2)

    def sorted_inputs(tokens, weights, layout):
        return compute.EPExpertComputeMixin._sort_tokens_for_grouped_mm(
            owner, tokens, layout, weights, recv_counts=counts
        )

    def run():
        live = [
            ((torch.arange(12.0).view(3, 4) + i).requires_grad_(), (torch.eye(3) + i).t().requires_grad_())
            for i in range(len(layouts))
        ]
        observations = []

        def body(tokens, weights, layout):
            sorted_tokens, offsets, rows, sorted_weights, ids, inv_map = sorted_inputs(tokens, weights, layout)
            observations.append(
                (
                    active_recompute_scope().is_recompute,
                    tuple(t.detach() for t in (sorted_tokens, offsets, rows, sorted_weights, ids, inv_map)),
                )
            )
            return (sorted_tokens.square() * sorted_weights[:, None]).sum(dim=1)

        scoped = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))
        # Both forwards use the same owner before either frame recomputes.
        outputs = [
            scoped(body, tokens, weights, layout) for (tokens, weights), layout in zip(live, layouts, strict=True)
        ]
        for output in outputs:
            output.backward(torch.tensor([0.5, -1.0, 1.25, -0.75, 2.0]))
        grads = [(tokens.grad, weights.grad) for tokens, weights in live]
        return outputs, grads, observations

    with (
        patch.object(compute, "build_routing_sort_plan", wraps=_counting_sort) as build,
        patch.dict("os.environ", {"HALO_OPT_REPLAY_MOE_SORT": "0"}),
    ):
        want_outputs, want_grads, want_observations = run()
        assert build.call_count == 4
        build.reset_mock()
        with patch.dict("os.environ", {"HALO_OPT_REPLAY_MOE_SORT": "1"}):
            got_outputs, got_grads, got_observations = run()
            assert build.call_count == 2

            # A nested scope can reuse the same owner. Replay must gather the current tensors.
            outer, inner = RecomputeScope(), RecomputeScope()
            tokens, weights = torch.arange(12.0).view(3, 4), torch.zeros(3, 3)
            with outer:
                sorted_inputs(tokens, weights, layouts[0])
                with inner:
                    sorted_inputs(tokens, weights, layouts[1])
            with outer:
                with inner:
                    inner_result = sorted_inputs(tokens + 13, weights + 2, layouts[1])
                outer_result = sorted_inputs(tokens + 5, weights + 3, layouts[0])
            assert build.call_count == 4
        with patch.dict("os.environ", {"HALO_OPT_REPLAY_MOE_SORT": "0"}):
            for got, want in (
                (inner_result, sorted_inputs(tokens + 13, weights + 2, layouts[1])),
                (outer_result, sorted_inputs(tokens + 5, weights + 3, layouts[0])),
            ):
                assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))

    assert all(torch.equal(a, b) for a, b in zip(got_outputs, want_outputs, strict=True))
    for (dx, dw), (want_dx, want_dw), layout in zip(got_grads, want_grads, layouts, strict=True):
        assert torch.equal(dx, want_dx)
        assert torch.equal(dw, want_dw)
        assert torch.count_nonzero(dw[layout < 0]) == 0
        assert dx.abs().sum() > 0 and dw.abs().sum() > 0
    assert [recompute for recompute, _ in got_observations] == [False, False, True, True]
    for (_, got), (_, want) in zip(got_observations, want_observations, strict=True):
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_checkpoint_sort_replays_integer_maps_and_recomputes_live_values():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
