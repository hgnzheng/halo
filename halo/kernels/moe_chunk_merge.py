"""Merge two intranode EP8 receives in source order without a concatenation buffer."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["first", "rank"])
def join_chunks_kernel(X1, X2, Y, Order, first, Id1, Id2, Id, W1, W2, W, P1, P2, Inverse, rank, META: tl.constexpr):
    row = tl.program_id(0)
    if META:
        # Each prefix table has one row per sender and one column per receiver.
        idx = tl.arange(0, 8) * 8 + rank
        left = tl.load(P1 + idx)
        right = tl.load(P2 + idx)
        sender = tl.sum((left + right <= row).to(tl.int32), 0)
        end = tl.load(P1 + sender * 8 + rank)
        prior = tl.load(P2 + (sender - 1) * 8 + rank, mask=sender > 0, other=0)
        source = tl.where(row < end + prior, row - prior, first + row - end)
        tl.store(Order + row, source)
        tl.store(Inverse + source, row)
    else:
        source = tl.load(Order + row).to(tl.int32)
    cols = tl.arange(0, 2048)
    slots = tl.arange(0, 8)
    if source < first:
        x = tl.load(X1 + source * 2048 + cols)
        if META:
            ids = tl.load(Id1 + source * 8 + slots)
            gates = tl.load(W1 + source * 8 + slots)
    else:
        part = source - first
        x = tl.load(X2 + part * 2048 + cols)
        if META:
            ids = tl.load(Id2 + part * 8 + slots)
            gates = tl.load(W2 + part * 8 + slots)
    tl.store(Y + row * 2048 + cols, x)
    if META:
        tl.store(Id + row * 8 + slots, ids)
        tl.store(W + row * 8 + slots, gates)


def can_join(chunks, rank):
    if not 0 <= rank < 8:
        return False
    for x, ids, weights, handle, _ in chunks:
        if not (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and 0 < len(x) < 2**18
            and x.shape == (len(x), 2048)
            and ids.shape == weights.shape == (len(x), 8)
            and ids.dtype in (torch.int32, torch.int64)
            and weights.dtype == torch.float32
            and handle[0].shape == (8, 8)
            and handle[0].dtype == torch.int32
            and all(t.device == x.device and t.is_contiguous() for t in (x, ids, weights, handle[0]))
        ):
            return False
    return chunks[0][1].dtype == chunks[1][1].dtype and chunks[0][0].device == chunks[1][0].device


def join_chunks(chunks, rank):
    (a, i, w, h, _), (b, j, v, k, _) = chunks
    n = len(a) + len(b)
    x = a.new_empty((n, 2048))
    ids, weights = i.new_empty((n, 8)), w.new_empty((n, 8))
    order = a.new_empty(n, dtype=torch.long)
    inverse = torch.empty_like(order)
    join_chunks_kernel[(n,)](
        a, b, x, order, len(a), i, j, ids, w, v, weights, h[0], k[0], inverse, rank, True, num_warps=4
    )
    return x, ids, weights, order, inverse


def join_chunk_grads(a, b, order):
    y = a.new_empty((len(order), 2048))
    join_chunks_kernel[(len(y),)](a, b, y, order, len(a), *([None] * 9), 0, False, num_warps=4)
    return y


class ExpertRows(NamedTuple):
    tokens: torch.Tensor
    experts: torch.Tensor
    offsets: torch.Tensor
    prefix: torch.Tensor


@triton.jit(do_not_specialize=["rank", "rows", "second"])
def expert_destination_kernel(Tokens, Experts, Prefix, OtherTokens, OtherEnds, OtherPrefix, Dest, rank, rows, second):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    valid = i < rows
    token = tl.load(Tokens + i, mask=valid, other=0).to(tl.int32)
    expert = tl.load(Experts + i, mask=valid, other=0).to(tl.int32)
    ends = tl.load(Prefix + tl.arange(0, 8) * 8 + rank)
    sender = tl.sum((token[:, None] >= ends[None, :]).to(tl.int32), 1)
    # A includes B's earlier senders. B also includes A's rows from this sender.
    prior = sender + second - 1
    limit = tl.load(OtherPrefix + prior * 8 + rank, mask=valid & (prior >= 0), other=0)
    lo = tl.load(OtherEnds + expert - 1, mask=valid & (expert > 0), other=0)
    hi = tl.load(OtherEnds + expert, mask=valid, other=0)
    while tl.max(hi - lo, 0) > 0:
        mid = (lo + hi) // 2
        row = tl.load(OtherTokens + mid, mask=lo < hi, other=0).to(tl.int32)
        move = (lo < hi) & (row < limit)
        hi = tl.where(move, hi, mid)
        lo = tl.where(move, mid + 1, lo)
    tl.store(Dest + i, i + lo, mask=valid)


def expert_destinations(a: ExpertRows, b: ExpertRows, rank):
    """Merge two expert-major layouts, with A before B within each (expert, sender)."""
    if a.tokens.is_cuda and all(x.prefix.shape == (8, 8) and x.prefix.is_contiguous() for x in (a, b)):
        outputs = []
        for second, (x, other) in enumerate(((a, b), (b, a))):
            dest = torch.empty_like(x.tokens, dtype=torch.int32)
            expert_destination_kernel[(triton.cdiv(len(dest), 128),)](
                x.tokens,
                x.experts,
                x.prefix,
                other.tokens,
                other.offsets,
                other.prefix,
                dest,
                rank,
                len(dest),
                second,
                num_warps=4,
            )
            outputs.append(dest)
        return outputs

    def keys(x):
        ends = x.prefix[:, rank].contiguous()
        senders = torch.searchsorted(ends, x.tokens.to(ends.dtype), right=True, out_int32=True)
        return x.experts.to(torch.int32) * len(ends) + senders

    left, right = keys(a), keys(b)
    return (
        torch.arange(len(left), device=left.device) + torch.searchsorted(right, left),
        torch.arange(len(right), device=right.device) + torch.searchsorted(left, right, right=True),
    )


@triton.jit(do_not_specialize=["first"])
def pack_operands_kernel(X1, X2, G1, G2, D1, D2, X, G, first, K: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, K)
    n = tl.arange(0, N)
    if row < first:
        dest = tl.load(D1 + row)
        x = tl.load(X1 + row * K + k)
        g = tl.load(G1 + row * N + n)
    else:
        other = row - first
        dest = tl.load(D2 + other)
        x = tl.load(X2 + other * K + k)
        g = tl.load(G2 + other * N + n)
    tl.store(X + dest * K + k, x)
    tl.store(G + dest * N + n, g)


def pack_operands(a, b, destinations):
    """Reconstruct the two contiguous operands of one full weight gradient, with no concatenation scratch."""
    rows = len(a[0]) + len(b[0])
    k, n = a[0].size(1), a[1].size(1)
    x, g = a[0].new_empty((rows, k)), a[1].new_empty((rows, n))
    if x.is_cuda and rows < 2**20 and (k, n) in ((512, 2048), (2048, 1024)):
        pack_operands_kernel[(rows,)](a[0], b[0], a[1], b[1], *destinations, x, g, len(a[0]), k, n, num_warps=4)
    else:
        for (src_x, src_g), dest in zip((a, b), destinations, strict=True):
            index = dest.long()
            x.index_copy_(0, index, src_x)
            g.index_copy_(0, index, src_g)
    return x, g


def warm_operand_packing(device):
    prefix = torch.ones((8, 8), dtype=torch.int32, device=device)
    token = torch.zeros(1, device=device, dtype=torch.long)
    offsets = torch.ones(32, device=device, dtype=torch.int32)
    for dtype in (torch.int32, torch.int64):
        rows = ExpertRows(token, token.to(dtype), offsets, prefix)
        dest = expert_destinations(rows, rows, 0)
    for k, n in ((512, 2048), (2048, 1024)):
        pair = tuple(torch.zeros((1, w), dtype=torch.bfloat16, device=device) for w in (k, n))
        pack_operands(pair, pair, dest)
