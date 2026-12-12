"""Compare eager execution and graph replay under the same physical memory constraint."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.distributed as dist

from halo.hardware import DeviceCapabilities, physical_budget
from halo.runtime.collectives import collective_device

__all__ = ["DeviceCapabilities", "ExecutionPlan", "compute_rank_min_budget", "select_equal_memory_plan"]


def _reduce(values, op, dtype, group):
    if not dist.is_available() or not dist.is_initialized():
        return values
    vote = torch.tensor(values, dtype=dtype, device=collective_device(group))
    dist.all_reduce(vote, op=op, group=group)
    return vote.tolist()


def compute_rank_min_budget(free_bytes: int, total_bytes: int, reserve_frac: float = 0.10, comm_group=None) -> int:
    """COLLECTIVE. Return the smallest usable byte count, including a zero veto from any rank."""
    local = physical_budget(free_bytes, total_bytes, reserve_frac)
    return _reduce([local], dist.ReduceOp.MIN, torch.int64, comm_group)[0]


@dataclass(frozen=True)
class ExecutionPlan:
    mode: Literal["eager", "graph"]
    retention_bytes: int
    eager_cost: float
    graph_cost: float


def select_equal_memory_plan(
    eager_cost_fn: Callable[[int], float],
    graph_cost_fn: Callable[[int], float],
    budget_bytes: int,
    *,
    graph_pool_bytes: int = 0,
    min_gain: float = 0.0,
    comm_group=None,
) -> ExecutionPlan:
    """COLLECTIVE. Price both retention budgets and compare the slowest rank of each arm.

    Cost functions read warmup measurements or estimate time for the supplied retention bytes.
    A missing sample, insufficient space, or a tie keeps eager execution.
    """
    if min(budget_bytes, graph_pool_bytes) < 0 or not 0 <= min_gain < 1:
        raise ValueError("Expected nonnegative byte counts and min_gain in [0, 1)")
    eager, graph = _reduce(
        [budget_bytes, max(0, budget_bytes - graph_pool_bytes)], dist.ReduceOp.MIN, torch.int64, comm_group
    )
    a = eager_cost_fn(eager)
    b = graph_cost_fn(graph) if graph else math.inf
    valid = all(math.isfinite(cost) and cost > 0 for cost in (a, b))
    a, b, veto = _reduce([a, b, float(not valid)], dist.ReduceOp.MAX, torch.float64, comm_group)
    if not veto and b < (1 - min_gain) * a:
        return ExecutionPlan("graph", graph, a, b)
    return ExecutionPlan("eager", eager, a, b)
