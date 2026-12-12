"""TP2 token shards for saved decoder inputs and the backward column reductions."""

import torch
import torch.distributed as dist

SEQUENCE_ROWS = 4096


def uses_sequence_checkpoint(tokens):
    return tokens > SEQUENCE_ROWS


def supports_replay_workload(batch, length):
    """Both dimensions must be static. Memory admission accounts for unsharded graph inputs."""
    return type(batch) is int and batch > 0 and type(length) is int and length > 0


def checkpoint_input_rows(tokens):
    return (tokens + 1) // 2 if uses_sequence_checkpoint(tokens) else tokens


def checkpoint_decoder(checkpoint, run, x, group):
    """COLLECTIVE on recompute. Save one half of a replicated residual per TP rank."""
    tokens = x.numel() // x.size(-1)
    if not uses_sequence_checkpoint(tokens):
        return checkpoint(run, x)
    count = checkpoint_input_rows(tokens)
    rank = dist.get_rank(group)
    # Saved tensor hooks must not close over x, which would keep the entire input alive.
    address, shape = x.data_ptr(), x.shape

    def pack(t):
        if t.shape != shape or t.data_ptr() != address:
            return t.detach()
        rows = t.flatten(0, -2)[rank * count : (rank + 1) * count]
        shard = t.new_empty(count, t.size(-1))
        shard[: len(rows)].copy_(rows)
        if len(rows) < count:
            shard[-1].zero_()
        return (shard,)

    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        (shard,) = saved
        full = shard.new_empty(2 * count, shard.size(-1))
        dist.all_gather_into_tensor(full, shard, group=group)
        return full[:tokens].view(shape)

    # The non-reentrant checkpoint installs its own inner hooks for the layer math.
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        return checkpoint(run, x)


def column_weight_gradients(x, dx, grads, group):
    """COLLECTIVE. Sum dx in place while computing one full-token GEMM per column weight."""
    rows = x.flatten(0, -2)

    def weight_gradient(grad):
        return grad.flatten(0, -2).T @ rows

    if len(rows) < SEQUENCE_ROWS or dx.numel() % 2:
        work = dist.all_reduce(dx, group=group, async_op=True)
        dw = tuple(weight_gradient(g) for g in grads)
        work.wait()
        return dw

    # The first GEMM covers the scatter, the remaining GEMMs cover the gather.
    # Reuse dx only after the scatter has consumed it. Both norms need replicated dx.
    # An odd number of rows can split the middle token since only the gathered gradient is consumed.
    full = dx.view(-1)
    shard = full.new_empty(full.numel() // 2)
    scatter = dist.reduce_scatter_tensor(shard, full, group=group, async_op=True)
    first = weight_gradient(grads[0])
    scatter.wait()
    gather = dist.all_gather_into_tensor(full, shard, group=group, async_op=True)
    rest = tuple(weight_gradient(g) for g in grads[1:])
    gather.wait()
    return first, *rest
