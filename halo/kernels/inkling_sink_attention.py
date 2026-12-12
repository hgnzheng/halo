"""Tiled causal attention with Inkling's per-query relative logits and zero-valued sink.

Inputs use logical BHSD strides. Outputs use BSHD, as expected by the attention
interface. Each dKV program owns one KV head and sums its query heads in FP32.
"""

import torch
import triton
import triton.language as tl

from halo.kernels import inkling_mini

_saved_attention_layouts = {}


@triton.jit
def _matrix(X, b, h, rows, d, st: tl.constexpr, length: tl.constexpr):
    base = b * st[0] + h.to(tl.int64) * st[1]
    offsets = base + rows[:, None].to(tl.int64) * st[2] + d[None, :] * st[3]
    return tl.load(X + offsets, rows[:, None] < length, other=0)


@triton.jit
def _scores(
    q, k, Bias, b, h, m, n, first, valid, st: tl.constexpr, S: tl.constexpr, E: tl.constexpr, SCALE: tl.constexpr
):
    distance = m[:, None] - n[None, :]
    base = b * st[0] + h.to(tl.int64) * st[1]
    offsets = base + m[:, None].to(tl.int64) * st[2] + distance.to(tl.int64) * st[3]
    bias = tl.load(Bias + offsets, (m[:, None] < S) & (distance >= 0) & (distance < E), other=0)
    scores = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE + bias.to(tl.float32)
    allowed = (distance >= 0) & (n[None, :] >= first[:, None]) & valid[None, :]
    return tl.where(allowed, scores, -float("inf"))


@triton.jit
def _forward(
    Q,
    K,
    V,
    Bias,
    Sink,
    First,
    Valid,
    Y,
    FreeY,
    Lse,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BS: tl.constexpr,
    SS: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    SAVE: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    i, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    m = i * M + tl.arange(0, M)
    d = tl.arange(0, D)
    q = _matrix(Q, b, h, m, d, QS, S)
    first = tl.load(First + b * S + m, m < S, other=S)
    hi = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, D), 0, tl.float32)
    lo = tl.maximum(i * M + 1 - WINDOW, 0) // N
    for j in range(lo, tl.cdiv((i + 1) * M, N)):
        n = j * N + tl.arange(0, N)
        valid = tl.load(Valid + b * S + n, n < S, other=0) != 0
        k = _matrix(K, b, h // G, n, d, KS, S)
        v = _matrix(V, b, h // G, n, d, VS, S)
        scores = _scores(q, k, Bias, b, h, m, n, first, valid, BS, S, E, SCALE)
        new_hi = tl.maximum(hi, tl.max(scores, 1))
        # On an empty row, (-inf) - 0 leaves all real-key probabilities zero.
        safe_hi = tl.where(new_hi == -float("inf"), 0.0, new_hi)
        alpha = tl.exp(hi - safe_hi)
        p = tl.exp(scores - safe_hi[:, None])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        den = den * alpha + tl.sum(p, 1)
        hi = new_hi
    lse = hi + tl.log(tl.where(den > 0, den, 1.0))
    free = (acc / tl.where(den > 0, den, 1.0)[:, None]).to(q.dtype)
    sink_off = b * SS[0] + h.to(tl.int64) * SS[1] + m.to(tl.int64) * SS[2]
    sink = tl.load(Sink + sink_off, m < S, other=0).to(tl.float32)
    share = tl.sigmoid(lse - sink)
    off = ((b * S + m[:, None]) * H + h) * D + d[None, :]
    tl.store(Y + off, free.to(tl.float32) * share[:, None], m[:, None] < S)
    if SAVE:
        tl.store(FreeY + off, free, m[:, None] < S)
        tl.store(Lse + (b * H + h) * S + m, lse, m < S)


@triton.jit
def _dq(
    Q,
    K,
    V,
    Bias,
    Sink,
    First,
    Valid,
    FreeY,
    Lse,
    DY,
    DQ,
    DB,
    DSink,
    DFree,
    Delta,
    Prob,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BS: tl.constexpr,
    SS: tl.constexpr,
    DYS: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    BIAS_GRAD: tl.constexpr,
    SAVE_PROB: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    WRITE_DELTA: tl.constexpr = True,
):
    i, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    m = i * M + tl.arange(0, M)
    d = tl.arange(0, D)
    q = _matrix(Q, b, h, m, d, QS, S)
    first = tl.load(First + b * S + m, m < S, other=S)
    row = (b * H + h) * S + m
    off = ((b * S + m[:, None]) * H + h) * D + d[None, :]
    free = tl.load(FreeY + off, m[:, None] < S, other=0).to(tl.float32)
    dy = _matrix(DY, b, h, m, d, DYS, S).to(tl.float32)
    lse = tl.load(Lse + row, m < S, other=0)
    sink_off = b * SS[0] + h.to(tl.int64) * SS[1] + m.to(tl.int64) * SS[2]
    sink = tl.load(Sink + sink_off, m < S, other=0).to(tl.float32)
    share = tl.sigmoid(lse - sink)
    dlse = tl.sum(dy * free, 1) * share * (1.0 - share)
    dfree = (dy * share[:, None]).to(q.dtype)
    delta = tl.sum(dfree.to(tl.float32) * free, 1) - dlse
    tl.store(DSink + row, -dlse, m < S)
    tl.store(DFree + off, dfree, m[:, None] < S)
    if WRITE_DELTA:
        tl.store(Delta + row, delta, m < S)
    safe_lse = tl.where(lse == -float("inf"), 0.0, lse)
    bias_row = (b * S + m) * H + h
    dq = tl.full((M, D), 0.0, tl.float32)
    lo = tl.maximum(i * M + 1 - WINDOW, 0) // N
    for j in range(lo, tl.cdiv((i + 1) * M, N)):
        n = j * N + tl.arange(0, N)
        valid = tl.load(Valid + b * S + n, n < S, other=0) != 0
        k = _matrix(K, b, h // G, n, d, KS, S)
        v = _matrix(V, b, h // G, n, d, VS, S)
        scores = _scores(q, k, Bias, b, h, m, n, first, valid, BS, S, E, SCALE)
        p = tl.exp(scores - safe_lse[:, None])
        ds = p * (tl.dot(dfree, tl.trans(v), input_precision="ieee") - delta[:, None])
        if BIAS_GRAD:
            dist = m[:, None] - n[None, :]
            if SAVE_PROB:
                tl.store(Prob + bias_row[:, None] * E + dist, p, (m[:, None] < S) & (dist >= 0) & (dist < E))
            tl.store(DB + bias_row[:, None] * E + dist, ds, (m[:, None] < S) & (dist >= 0) & (dist < E))
        dq += tl.dot(ds.to(k.dtype), k, input_precision="ieee")
    tl.store(DQ + off, dq * SCALE, m[:, None] < S)
    # Fill relative distances to the left of the visited key range. Every
    # compact-bias gradient has exactly one writer, including unreachable keys.
    if BIAS_GRAD:
        until = m - lo * N + 1
        for j in range((i * M - lo * N + 1) // N, tl.cdiv(E, N)):
            dist = j * N + tl.arange(0, N)
            tl.store(
                DB + bias_row[:, None] * E + dist[None, :],
                0.0,
                (m[:, None] < S) & (dist[None, :] >= until[:, None]) & (dist[None, :] < E),
            )


@triton.jit
def _dkv(
    Q,
    K,
    V,
    Bias,
    First,
    Valid,
    Lse,
    DFree,
    Delta,
    DK,
    DV,
    QS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    j, kv, b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    n = j * N + tl.arange(0, N)
    d = tl.arange(0, D)
    valid = tl.load(Valid + b * S + n, n < S, other=0) != 0
    k = _matrix(K, b, kv, n, d, KS, S)
    v = _matrix(V, b, kv, n, d, VS, S)
    dk = tl.full((N, D), 0.0, tl.float32)
    dv = tl.full((N, D), 0.0, tl.float32)
    for g in range(G):
        h = kv * G + g
        for i in range(j * N // M, tl.cdiv(tl.minimum(S, (j + 1) * N + WINDOW - 1), M)):
            m = i * M + tl.arange(0, M)
            q = _matrix(Q, b, h, m, d, QS, S)
            first = tl.load(First + b * S + m, m < S, other=S)
            scores = _scores(q, k, Bias, b, h, m, n, first, valid, BS, S, E, SCALE)
            row = (b * H + h) * S + m
            off = ((b * S + m[:, None]) * H + h) * D + d[None, :]
            dfree = tl.load(DFree + off, m[:, None] < S, other=0)
            delta = tl.load(Delta + row, m < S, other=0.0)
            lse = tl.load(Lse + row, m < S, other=0.0)
            p = tl.exp(scores - tl.where(lse == -float("inf"), 0.0, lse)[:, None])
            ds = p * (tl.dot(dfree, tl.trans(v), input_precision="ieee") - delta[:, None])
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision="ieee")
            dv += tl.dot(tl.trans(p.to(q.dtype)), dfree, input_precision="ieee")
    off = ((b * (H // G) + kv) * S + n[:, None]) * D + d[None, :]
    tl.store(DK + off, dk * SCALE, n[:, None] < S)
    tl.store(DV + off, dv, n[:, None] < S)


@triton.jit
def _dkv_saved(
    Q,
    DFree,
    Prob,
    DS,
    DK,
    DV,
    QS: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # dQ already computed the same BF16 P and dS for each valid query/key pair.
    # P has the compact distance layout of the required bias adjoint.
    j, kv, b = tl.program_id(0), tl.program_id(1), tl.program_id(2).to(tl.int64)
    n = j * N + tl.arange(0, N)
    d = tl.arange(0, D)
    dk = tl.full((N, D), 0.0, tl.float32)
    dv = tl.full((N, D), 0.0, tl.float32)
    for g in range(G):
        h = kv * G + g
        for i in range(j * N // M, tl.cdiv(tl.minimum(S, (j + 1) * N + WINDOW - 1), M)):
            m = i * M + tl.arange(0, M)
            row = (b * S + m) * H + h
            dist = m[:, None] - n[None, :]
            off = row[:, None] * E + dist
            valid = (m[:, None] < S) & (n[None, :] < S) & (dist >= 0) & (dist < WINDOW) & (dist < E)
            ds = tl.load(DS + off, valid, 0.0)
            prob = tl.load(Prob + off, valid, 0.0)
            q = _matrix(Q, b, h, m, d, QS, S)
            grad = tl.load(DFree + row[:, None] * D + d[None, :], m[:, None] < S, 0.0)
            dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
            dv += tl.dot(tl.trans(prob), grad, input_precision="ieee")
    out = ((b * (H // G) + kv) * S + n[:, None]) * D + d[None, :]
    tl.store(DK + out, dk * SCALE, n[:, None] < S)
    tl.store(DV + out, dv, n[:, None] < S)


class _SinkAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, sink, first, valid, scale, window, save):
        b, h, s, d = q.shape
        out = q.new_empty((b, s, h, d))
        free = torch.empty_like(out) if save else out
        lse = q.new_empty((b, h, s), dtype=torch.float32) if save else out
        ctx.strides = q.stride(), k.stride(), v.stride(), bias.stride()
        ctx.shape = h, h // k.shape[1], s, d, bias.shape[-1], scale, window
        # Halve the key tile to expose more independent dKV blocks for GQA.
        # Retain the query ownership and reduction order across heads.
        key_tile = 32 if inkling_mini.options.w7_attn_tile else 64
        ctx.key_tile = key_tile
        _forward[(triton.cdiv(s, 64), h, b)](
            q,
            k,
            v,
            bias,
            sink,
            first,
            valid,
            out,
            free,
            lse,
            *ctx.strides,
            sink.stride(),
            *ctx.shape,
            save,
            64,
            key_tile,
            num_warps=4,
            num_stages=2,
        )
        if save:
            ctx.save_for_backward(q, k, v, bias, sink, first, valid, free, lse)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        q, k, v, bias, sink, first, valid, free, lse = ctx.saved_tensors
        b, h, s, _ = q.shape
        dq, dfree = torch.empty_like(free), torch.empty_like(free)
        dk, dv = (t.new_empty(t.shape) for t in (k, v))
        dsink = sink.new_empty((b, h, s, 1))
        dbias = bias.new_empty((b, s, h, bias.shape[-1])).transpose(1, 2) if ctx.needs_input_grad[3] else None
        h, g, s, d, extent, scale, window = ctx.shape
        reuse = (
            inkling_mini.options.w9_attention
            and dbias is not None
            and bias.dtype == q.dtype == torch.bfloat16
            and min(window, s) <= extent
            and b * s * h * extent * 2 <= (128 << 20)
        )
        check_layout = False
        saved_tile = ctx.key_tile
        if reuse and q.is_cuda:
            if inkling_mini.options.w13_sink_backward and b * k.size(1) * triton.cdiv(s, saved_tile) < 128:
                saved_tile = 16
            layout = (q.device, ctx.shape, ctx.strides, sink.stride(), dy.stride(), b, ctx.key_tile, saved_tile)
            admitted = _saved_attention_layouts.get(layout)
            if admitted is None:
                # The trunk warms both phases on real batches before capturing them.
                # A first encounter during capture uses the original dKV kernel.
                check_layout = not torch.cuda.is_current_stream_capturing()
                reuse = check_layout
            else:
                reuse = admitted
        write_delta = not reuse or check_layout or not inkling_mini.options.w13_sink_backward
        delta = torch.empty_like(lse) if write_delta else lse
        prob = bias.new_empty((b, s, h, extent)) if reuse else dq
        _dq[(triton.cdiv(s, 32), h, b)](
            q,
            k,
            v,
            bias,
            sink,
            first,
            valid,
            free,
            lse,
            dy,
            dq,
            dbias if dbias is not None else dq,
            dsink,
            dfree,
            delta,
            prob,
            *ctx.strides,
            sink.stride(),
            dy.transpose(1, 2).stride(),
            *ctx.shape,
            dbias is not None,
            reuse,
            32,
            ctx.key_tile,
            write_delta,
            num_warps=4,
            num_stages=2,
        )
        if reuse:
            _dkv_saved[(triton.cdiv(s, saved_tile), k.shape[1], b)](
                q,
                dfree,
                prob,
                dbias,
                dk,
                dv,
                q.stride(),
                *ctx.shape,
                32,
                saved_tile,
                num_warps=4,
                num_stages=2,
            )
        if not reuse or check_layout:
            reference_k = torch.empty_like(dk) if check_layout else dk
            reference_v = torch.empty_like(dv) if check_layout else dv
            _dkv[(triton.cdiv(s, ctx.key_tile), k.shape[1], b)](
                q,
                k,
                v,
                bias,
                first,
                valid,
                lse,
                dfree,
                delta,
                reference_k,
                reference_v,
                *ctx.strides,
                *ctx.shape,
                32,
                ctx.key_tile,
                num_warps=4,
                num_stages=2,
            )
        if check_layout:
            same = torch.equal(dk.view(torch.int16), reference_k.view(torch.int16)) and torch.equal(
                dv.view(torch.int16), reference_v.view(torch.int16)
            )
            _saved_attention_layouts[layout] = same
            if not same:
                dk, dv = reference_k, reference_v
        return dq.transpose(1, 2), dk, dv, dbias, dsink, None, None, None, None, None


def sink_attention(q, k, v, bias, sink, first, valid, scale, window):
    save = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, bias, sink))
    return _SinkAttention.apply(
        q,
        k,
        v,
        bias,
        sink.expand(*q.shape[:3], 1),
        first.contiguous(),
        valid.contiguous(),
        scale,
        q.shape[2] if window is None else window,
        save,
    )
