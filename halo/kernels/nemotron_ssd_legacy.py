"""Grouped Mamba-2 scan. Carry one FP32 state per chunk across the forward/backward boundary.

The score and its adjoint live in registers. Each chunk sees local document ordinals,
including a reset at its first token when the preceding chunk ends another document.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

_TILE = 64


@triton.jit
def _dot(a, b):
    # Compensated BF16 products retain the low parts of FP32 operands. Shared
    # B and C already contain exactly one BF16 component each.
    ah, bh = a.to(tl.bfloat16), b.to(tl.bfloat16)
    low = tl.full((a.shape[0], b.shape[1]), 0, tl.float32)
    if a.dtype != tl.bfloat16:
        low = tl.dot((a - ah.to(tl.float32)).to(tl.bfloat16), bh, low)
    if b.dtype != tl.bfloat16:
        low = tl.dot(ah, (b - bh.to(tl.float32)).to(tl.bfloat16), low)
    return tl.dot(ah, bh, low)


@triton.jit
def _segment_add(left, left_reset, right, right_reset):
    return tl.where(right_reset != 0, right, left + right), left_reset | right_reset


@triton.jit
def _decays(Gate, Seq, row, t, h, length, H: tl.constexpr, T: tl.constexpr, PACKED: tl.constexpr):
    valid = t < length
    g = tl.load(Gate + (row * length + t) * H + h, valid, 0).to(tl.float32)
    if PACKED:
        cur = tl.load(Seq + row * length + t, valid, 0)
        prev = tl.load(Seq + row * length + t - 1, valid & (t > 0), 0)
        reset = valid & ((t == 0) | (cur != prev))
        segment = tl.cumsum(reset.to(tl.int32))
    else:
        reset = t == 0
        segment = tl.cumsum(reset.to(tl.int32))
    last = tl.max(segment, 0)
    if PACKED:
        cs, _ = tl.associative_scan((g, reset.to(tl.int32)), 0, _segment_add)
    else:
        cs = tl.cumsum(g)
    total = tl.sum(tl.where(tl.arange(0, T) == T - 1, cs, 0), 0)
    left = tl.where(valid & (segment == 0), tl.exp(cs), 0.0)
    right = tl.where(valid & (segment == last), tl.exp(total - cs), 0.0)
    carry = tl.where(last == 0, tl.exp(total), 0.0)
    return cs, segment, left, right, carry, reset


@triton.jit(do_not_specialize=["length", "chunks"])
def _states(
    KV,
    Vals,
    Gate,
    Seq,
    States,
    length,
    chunks,
    H: tl.constexpr,
    GR: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
    PACKED: tl.constexpr,
    REVERSE: tl.constexpr,
):
    bh = tl.program_id(0)
    row, h = bh // H, bh % H
    group = h // (H // GR)
    ki = tl.program_id(1) * P + tl.arange(0, P)
    vi = tl.program_id(2) * P + tl.arange(0, P)
    state = tl.full((P, P), 0, tl.float32)
    for step in range(chunks):
        c = chunks - 1 - step if REVERSE else step
        t = c * T + tl.arange(0, T)
        _, _, left, right, carry, _ = _decays(Gate, Seq, row, t, h, length, H, T, PACKED)
        slot = ((row * chunks + c) * H + h).to(tl.int64) * K * V
        tl.store(States + slot + ki[:, None] * V + vi[None, :], state)
        k = tl.load(KV + ((row * length + t) * GR + group)[:, None] * K + ki[None, :], t[:, None] < length, 0)
        v = tl.load(Vals + ((row * length + t) * H + h)[:, None] * V + vi[None, :], t[:, None] < length, 0).to(
            tl.float32
        )
        w = left if REVERSE else right
        state = state * carry + _dot(tl.trans(k), v * w[:, None])


@triton.jit(do_not_specialize=["length", "chunks"])
def _outputs(
    Q,
    Key,
    Val,
    Gate,
    Seq,
    S,
    Out,
    DO,
    DS,
    DQ,
    DK,
    DV,
    DG,
    length,
    chunks,
    H: tl.constexpr,
    GR: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    PACKED: tl.constexpr,
    BWD: tl.constexpr,
):
    c, bh = tl.program_id(0), tl.program_id(1)
    row, h = bh // H, bh % H
    t = c * T + tl.arange(0, T)
    valid = t < length
    group = h // (H // GR)
    idx_k = ((row * length + t) * GR + group)[:, None] * K + tl.arange(0, K)[None, :]
    idx_h = (row * length + t) * H + h
    idx_v = idx_h[:, None] * V + tl.arange(0, V)[None, :]
    slot = ((row * chunks + c) * H + h).to(tl.int64) * K * V
    idx_s = slot + tl.arange(0, K)[:, None] * V + tl.arange(0, V)[None, :]
    cs, segment, left, right, carry, reset = _decays(Gate, Seq, row, t, h, length, H, T, PACKED)
    local = (segment[:, None] == segment[None, :]) & (t[:, None] >= t[None, :])
    diff = tl.where(local, cs[:, None] - cs[None, :], -float("inf"))
    decay = tl.exp(diff)
    q = tl.load(Q + idx_k, valid[:, None], 0)
    k = tl.load(Key + idx_k, valid[:, None], 0)
    v = tl.load(Val + idx_v, valid[:, None], 0).to(tl.float32)
    state = tl.load(S + idx_s)
    scores = _dot(q, tl.trans(k)) * decay
    off = _dot(q, state) * left[:, None]
    if not BWD:
        tl.store(Out + idx_v, off + _dot(scores, v), valid[:, None])
    else:
        dy = tl.load(DO + idx_v, valid[:, None], 0).to(tl.float32)
        ds = tl.load(DS + idx_s)
        dscore = _dot(dy, tl.trans(v))
        ds_local = dscore * decay
        dq = _dot(ds_local, k) + _dot(dy * left[:, None], tl.trans(state))
        dk = _dot(tl.trans(ds_local), q) + _dot(v * right[:, None], tl.trans(ds))
        tail = _dot(k, ds) * right[:, None]
        dv = _dot(tl.trans(scores), dy) + tail
        # dg[p] sees each local interval j < p <= i, plus contributions
        # crossing either chunk edge, and the state crossing both edges.
        intervals = dscore * scores
        stop = tl.sum(intervals, 1) + tl.sum(dy * off, 1)
        start = tl.sum(intervals, 0)
        end_grad = tl.sum(v * tail, 1)
        if PACKED:
            lane = tl.arange(0, T)
            last_in_segment = segment != tl.gather(segment, tl.minimum(lane + 1, T - 1), 0)
            dg, _ = tl.associative_scan((stop - start, last_in_segment.to(tl.int32)), 0, _segment_add, reverse=True)
        else:
            dg = tl.cumsum(stop - start, 0, reverse=True)
        dg += tl.cumsum(end_grad, 0) - end_grad + carry * tl.sum(tl.sum(state * ds, 1), 0)
        idx_head_k = idx_h[:, None] * K + tl.arange(0, K)[None, :]
        tl.store(DQ + idx_head_k, dq, valid[:, None])
        tl.store(DK + idx_head_k, dk, valid[:, None])
        tl.store(DV + idx_v, dv, valid[:, None])
        tl.store(DG + idx_h, tl.where(reset, 0.0, dg), valid)


def _boundary_states(key, value, gate, seq_idx, reverse):
    batch, length, heads, width = value.shape
    groups, keys = key.shape[-2:]
    chunks = triton.cdiv(length, _TILE)
    states = value.new_empty((batch, chunks, heads, keys, width), dtype=torch.float32)
    _states[(batch * heads, keys // 32, width // 32)](
        key,
        value,
        gate,
        seq_idx,
        states,
        length,
        chunks,
        heads,
        groups,
        keys,
        width,
        _TILE,
        32,
        seq_idx is not None,
        reverse,
        num_warps=2,
    )
    return states


class GroupedSSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, g, seq_idx):
        batch, length, heads, width = v.shape
        groups, keys = k.shape[-2:]
        chunks = triton.cdiv(length, _TILE)
        state = _boundary_states(k, v, g, seq_idx, False)
        y = torch.empty_like(v)
        _outputs[(chunks, batch * heads)](
            q,
            k,
            v,
            g,
            seq_idx,
            state,
            y,
            None,
            None,
            None,
            None,
            None,
            None,
            length,
            chunks,
            heads,
            groups,
            keys,
            width,
            _TILE,
            seq_idx is not None,
            False,
            num_warps=2,
        )
        ctx.save_for_backward(q, k, v, g, seq_idx, state)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, g, seq_idx, state = ctx.saved_tensors
        grad = grad.contiguous()
        batch, length, heads, width = v.shape
        groups, keys = k.shape[-2:]
        chunks = triton.cdiv(length, _TILE)
        ds = _boundary_states(q, grad, g, seq_idx, True)
        dq = v.new_empty((batch, length, heads, keys))
        dk, dv, dg = torch.empty_like(dq), torch.empty_like(v), torch.empty_like(g)
        _outputs[(chunks, batch * heads)](
            q,
            k,
            v,
            g,
            seq_idx,
            state,
            None,
            grad,
            ds,
            dq,
            dk,
            dv,
            dg,
            length,
            chunks,
            heads,
            groups,
            keys,
            width,
            _TILE,
            seq_idx is not None,
            True,
            num_warps=2,
        )

        # Each group shares B and C. Reduce head adjoints before rounding to the input dtype.
        def sum_heads(x):
            return x.unflatten(2, (groups, heads // groups)).sum(3)

        return sum_heads(dq).to(q.dtype), sum_heads(dk).to(k.dtype), dv, dg, None


def tiled_chunk_scan(x, dt, A, B, C, D, dt_bias, dt_softplus, dt_limit, seq_idx):
    delta = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        delta = torch.nn.functional.softplus(delta)
    delta = delta.clamp(*dt_limit).float()
    v = (x.float() * delta.unsqueeze(-1)).contiguous()
    g = (A.float() * delta).contiguous()
    # Bound temporary per-head dB/dC and reverse state storage on large batches.
    rows = max(1, 8192 // x.shape[1])
    outputs = []
    for start in range(0, x.shape[0], rows):
        span = slice(start, start + rows)
        ids = None if seq_idx is None else seq_idx[span].contiguous()
        outputs.append(GroupedSSD.apply(C[span].contiguous(), B[span].contiguous(), v[span], g[span], ids))
    y = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return torch.addcmul(y, x.float(), D.float()[:, None])
