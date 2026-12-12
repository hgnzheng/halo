"""BF16 expert exchange through the dispatch process group, without CUDA peer access."""

from typing import NamedTuple

import torch
import torch.distributed as dist

from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.kernels.histogram import sync_free_bincount


class _Layout(NamedTuple):
    # The two-chunk merger reads cumulative receive counts in sender order.
    ends: torch.Tensor
    tokens: int
    rows: torch.Tensor
    mask: torch.Tensor
    sends: list[int]
    receives: list[int]


class _Pending:
    def __init__(self):
        self.work = []

    def current_stream_wait(self):
        for work in self.work:
            work.wait()


class CollectiveEP(DeepEPBackend):
    """Send each token once per destination, preserving slot order and the exact reverse layout."""

    supports_two_chunk_dispatch = True
    supports_async_dispatch_backward = True

    def ensure(self, num_tokens, num_topk, *, deterministic):
        # No persistent transport arena.
        pass

    def _exchange(self, values, layout, pending, *, reverse=False):
        send, receive = layout.sends, layout.receives
        if reverse:
            send, receive = receive, send
        result = values.new_empty((sum(receive), *values.shape[1:]))
        pending.work.append(
            dist.all_to_all_single(
                result, values.contiguous(), receive, send, group=self._d.dispatch_group, async_op=True
            )
        )
        return result

    def dispatch_forward_async(self, x, topk_idx, topk_weights):
        group = self._d.dispatch_group
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        width = self._d.num_experts // size
        targets = topk_idx // width
        routed = targets.unsqueeze(0) == torch.arange(size, device=x.device)[:, None, None]
        active = routed.any(2)
        # Slot zero absorbs the -1 sentinel. Fixed extents avoid a CUDA
        # scalar read for bincount and another for dynamic nonzero.
        counts = sync_free_bincount(topk_idx.long() + 1, self._d.num_experts + 1, dtype=torch.int64)[1:]
        local = torch.cat((active.sum(1), counts))
        table = local.new_empty(size * local.numel())
        dist.all_gather_into_tensor(table, local, group=group)
        table = table.view(size, -1)
        sizes = table[:, :size]
        ends = sizes.cumsum(0)
        totals = table[:, size:].view(size, size, width)[:, rank].sum(0)
        # The variable all-to-all needs host split lists. Read all three
        # vectors together, then enumerate exactly that many token pairs.
        splits = torch.cat((sizes[rank], sizes[:, rank], totals)).tolist()
        sends, receives, experts = splits[:size], splits[size : 2 * size], splits[2 * size :]
        dest, rows = torch.nonzero_static(active, size=sum(sends)).unbind(1)
        mask = routed[dest, rows]
        layout = _Layout(ends, len(x), rows, mask, sends, receives)
        ids = (topk_idx.index_select(0, rows) % width).masked_fill(~mask, -1)
        weights = topk_weights.index_select(0, rows).masked_fill(~mask, 0)
        pending = _Pending()
        rx, ri, rw = (self._exchange(t, layout, pending) for t in (x.index_select(0, rows), ids, weights))
        return (rx, ri, rw, layout, experts), pending

    def dispatch_forward(self, x, topk_idx, topk_weights):
        result, pending = self.dispatch_forward_async(x, topk_idx, topk_weights)
        pending.current_stream_wait()
        return result

    def combine_backward_async(self, grad, handle):
        pending = _Pending()
        return self._exchange(grad.index_select(0, handle.rows), handle, pending), pending

    def combine_backward(self, grad, handle):
        result, pending = self.combine_backward_async(grad, handle)
        pending.current_stream_wait()
        return result

    def dispatch_backward_async(self, grad, weights, handle):
        pending = _Pending()
        values = self._exchange(grad, handle, pending, reverse=True)
        gates = None if weights is None else self._exchange(weights, handle, pending, reverse=True)
        hidden = grad.new_empty((handle.tokens, grad.size(1)))
        routes = None if weights is None else weights.new_zeros((handle.tokens, weights.size(1)))

        class Finish:
            def current_stream_wait(self):
                pending.current_stream_wait()
                # Distinct destinations contribute to the same source. Accumulate before BF16 rounding.
                acc = hidden.new_zeros(hidden.shape, dtype=torch.float32)
                hidden.copy_(acc.index_add_(0, handle.rows, values.float()))
                if gates is not None:
                    routes.index_add_(0, handle.rows, gates.masked_fill(~handle.mask, 0))

        return hidden, routes, Finish()

    def dispatch_backward(self, grad, weights, handle):
        hidden, routes, pending = self.dispatch_backward_async(grad, weights, handle)
        pending.current_stream_wait()
        return hidden, routes

    def combine_forward(self, x, topk_weights, handle):
        return self.dispatch_backward(x, None, handle)[0]
