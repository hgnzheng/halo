"""Adapt routing plans to the five outputs expected by the stock sorting checks."""

from contextlib import contextmanager
from unittest.mock import patch

from halo.kernels import moe_route_sort
from tests.common import route_sort_reference


def argsort_with_weights(experts, weights, local_experts, counts):
    plan = moe_route_sort._argsort_routing(experts, local_experts, counts)
    # Keep the reference gradient independent of the plan's custom backward.
    sorted_weights = weights.reshape(-1)[plan.sorted_slots]
    return plan.token_indices, sorted_weights, plan.expert_ids, plan.offsets, plan.inv_map


def _counting_sort_with_weights(experts, weights, local_experts, counts):
    plan = moe_route_sort._counting_sort(experts, local_experts, counts)
    return plan.token_indices, plan.permute_weights(weights), plan.expert_ids, plan.offsets, plan.inv_map


@contextmanager
def weighted_sorts():
    """Supply both sort callbacks while the CPU interpreter runs the stock comparisons and controls."""
    with (
        patch.object(route_sort_reference, "_argsort_routing", argsort_with_weights),
        patch.object(route_sort_reference, "_counting_sort", _counting_sort_with_weights),
    ):
        yield
