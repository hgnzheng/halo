"""TP2 row projections with two disjoint output buffers and one communication stream."""

from functools import lru_cache

import torch
import torch.distributed as dist


@lru_cache(maxsize=8)
def _communication_stream(device, group):
    return torch.cuda.Stream(device=device)


def row_sum(x, width, project, group, *, scatter=False):
    """COLLECTIVE. Project one half while NCCL sums the preceding half.

    Both downstream RMS norms consume replicated results. A scatter therefore
    needs its matching gather. Keep the two halves in the final allocation so
    there is no concatenation or partial weight-gradient accumulation.
    """
    rows = x.flatten(0, -2)
    split = x.size(-2) >= 2048 and len(rows) % 2 == 0
    result = rows.new_empty(len(rows), width)
    if not split:
        # No second GEMM to overlap. Order NCCL directly on the caller's stream.
        project(rows, result)
        dist.all_reduce(result, group=group, async_op=True).wait()
        return result.view(*x.shape[:-1], width)
    # One scratch shard is sufficient since its consumers serialize on the side stream.
    use_scatter = scatter and len(rows) % 4 == 0 and len(rows) < 8192
    shard = rows.new_empty(len(rows) // 4, width) if use_scatter else None
    main = torch.cuda.current_stream(x.device) if x.is_cuda else None
    comm = _communication_stream(x.device, group) if main is not None else None
    pending = []
    for src, dst in zip(rows.chunk(2), result.chunk(2), strict=True):
        project(src, dst)
        if comm is not None:
            comm.wait_stream(main)
        with torch.cuda.stream(comm):
            if shard is not None:
                if pending:
                    pending.pop().wait()  # Gloo must finish reading the shared shard first.
                # Work.wait on NCCL orders the current stream. The gather reads
                # the shard and writes back to the now-consumed GEMM output.
                dist.reduce_scatter_tensor(shard, dst, group=group, async_op=True).wait()
                work = dist.all_gather_into_tensor(dst, shard, group=group, async_op=True)
            else:
                work = dist.all_reduce(dst, group=group, async_op=True)
            if comm is not None:
                work.wait()
            else:
                pending.append(work)
    if main is not None:
        main.wait_stream(comm)
    for work in pending:
        work.wait()
    return result.view(*x.shape[:-1], width)


class RowLinear(torch.autograd.Function):
    """The row SUM has identity backward. Compute both gradients at full token extent."""

    @staticmethod
    def forward(ctx, x, weight, group):
        ctx.save_for_backward(x, weight)
        return row_sum(x, len(weight), lambda src, dst: torch.mm(src, weight.T, out=dst), group)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        return grad @ weight, grad.flatten(0, -2).T @ x.flatten(0, -2), None
