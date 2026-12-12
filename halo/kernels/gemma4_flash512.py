"""Causal BF16 attention for 512-wide Gemma heads, with one normalizer per query."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.gemma4_perf import nvtx_range


@triton.jit
def _load_pair(X, row, active):
    off = row[:, None].to(tl.int64) * 512 + tl.arange(0, 256)[None, :]
    return tl.load(X + off, active[:, None], 0.0), tl.load(X + off + 256, active[:, None], 0.0)


@triton.jit
def _store_pair(X, row, active, lo, hi):
    off = row[:, None].to(tl.int64) * 512 + tl.arange(0, 256)[None, :]
    tl.store(X + off, lo, active[:, None])
    tl.store(X + off + 256, hi, active[:, None])


@triton.jit
def _dot(a0, a1, b0, b1):
    return tl.dot(a1, tl.trans(b1), tl.dot(a0, tl.trans(b0)))


@triton.jit
def _forward(
    Q,
    K,
    V,
    Out,
    LSE,
    Starts,
    S,
    scale,
    H: tl.constexpr,
    G: tl.constexpr,
    PACKED: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    h = tl.program_id(1) % H
    base = tl.program_id(1) // H * S
    first = base + tl.program_id(0) * M
    stop = tl.minimum(first + M, base + S)
    m = first + tl.arange(0, M)
    qrow = m * H + h
    q0, q1 = _load_pair(Q, qrow, m < stop)
    lo = tl.full((M,), base, tl.int32)
    begin = base
    if PACKED:
        lo = tl.load(Starts + m, m < stop, base)
        begin = tl.load(Starts + first)

    maximum = tl.full((M,), -float("inf"), tl.float32)
    total = tl.zeros((M,), tl.float32)
    out0 = tl.zeros((M, 256), tl.float32)
    out1 = tl.zeros((M, 256), tl.float32)
    for start in range(begin, stop, N):
        n = start + tl.arange(0, N)
        kvrow = n * (H // G) + h // G
        k0, k1 = _load_pair(K, kvrow, n < stop)
        raw = _dot(q0, q1, k0, k1)
        allowed = (n[None, :] <= m[:, None]) & (n[None, :] >= lo[:, None])
        scores = tl.where(allowed, raw * scale, -float("inf"))
        peak = tl.maximum(maximum, tl.max(scores, 1))
        # A later document can have no visible key in the first few tiles.
        safe = tl.where(peak == -float("inf"), 0.0, peak)
        keep = tl.exp(maximum - safe)
        p = tl.exp(scores - safe[:, None])
        total = total * keep + tl.sum(p, 1)
        maximum = peak
        v0, v1 = _load_pair(V, kvrow, n < stop)
        prob = p.to(tl.bfloat16)
        out0 = tl.dot(prob, v0, out0 * keep[:, None])
        out1 = tl.dot(prob, v1, out1 * keep[:, None])

    tl.store(LSE + qrow, maximum + tl.log(total), m < stop)
    _store_pair(Out, qrow, m < stop, out0 / total[:, None], out1 / total[:, None])


@triton.jit
def _delta(Out, DO, Delta, rows, M: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    o0, o1 = _load_pair(Out, row, row < rows)
    d0, d1 = _load_pair(DO, row, row < rows)
    terms = o0.to(tl.float32) * d0.to(tl.float32) + o1.to(tl.float32) * d1.to(tl.float32)
    tl.store(Delta + row, tl.sum(terms, 1), row < rows)


@triton.jit
def _backward(
    Q,
    K,
    V,
    DO,
    LSE,
    Delta,
    DX,
    DV,
    Starts,
    Ends,
    S,
    scale,
    H: tl.constexpr,
    G: tl.constexpr,
    PACKED: tl.constexpr,
    KV: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # A program owns all 512 channels of either a Q tile or a shared K/V tile.
    # KV programs traverse the transposed score matrix and sum across G query heads.
    HEADS: tl.constexpr = H // G if KV else H
    GROUPS: tl.constexpr = G if KV else 1
    h = tl.program_id(1) % HEADS
    base = tl.program_id(1) // HEADS * S
    first = base + tl.program_id(0) * M
    stop = tl.minimum(first + M, base + S)
    m = first + tl.arange(0, M)
    row = m * HEADS + h
    active = m < stop
    begin = first if KV else base
    end = base + S if KV else stop
    if PACKED:
        if KV:
            end = tl.load(Ends + stop - 1)
            hi = tl.load(Ends + m, active, end)
        else:
            begin = tl.load(Starts + first)
            lo = tl.load(Starts + m, active, base)
    if KV:
        a0, a1 = _load_pair(K, row, active)
        b0, b1 = _load_pair(V, row, active)
        dv0 = tl.zeros((M, 256), tl.float32)
        dv1 = tl.zeros((M, 256), tl.float32)
    else:
        a0, a1 = _load_pair(Q, row, active)
        b0, b1 = _load_pair(DO, row, active)
        norm = tl.load(LSE + row, active, 0.0)[:, None]
        delta = tl.load(Delta + row, active, 0.0)[:, None]

    dx0 = tl.zeros((M, 256), tl.float32)
    dx1 = tl.zeros((M, 256), tl.float32)
    for g in range(GROUPS):
        for start in range(begin, end, N):
            n = start + tl.arange(0, N)
            if KV:
                other = n * H + h * G + g
                c0, c1 = _load_pair(Q, other, n < end)
                d0, d1 = _load_pair(DO, other, n < end)
                norm = tl.load(LSE + other, n < end, 0.0)[None, :]
                delta = tl.load(Delta + other, n < end, 0.0)[None, :]
                allowed = (n[None, :] >= m[:, None]) & (n[None, :] < end)
                if PACKED:
                    allowed &= n[None, :] < hi[:, None]
            else:
                other = n * (H // G) + h // G
                c0, c1 = _load_pair(K, other, n < end)
                d0, d1 = _load_pair(V, other, n < end)
                allowed = n[None, :] <= m[:, None]
                if PACKED:
                    allowed &= n[None, :] >= lo[:, None]
            raw = _dot(a0, a1, c0, c1)
            p = tl.exp(tl.where(allowed, raw * scale - norm, -float("inf")))
            dp = _dot(b0, b1, d0, d1)
            ds = (p * (dp - delta) * scale).to(tl.bfloat16)
            dx0 = tl.dot(ds, c0, dx0)
            dx1 = tl.dot(ds, c1, dx1)
            if KV:
                prob = p.to(tl.bfloat16)
                dv0 = tl.dot(prob, d0, dv0)
                dv1 = tl.dot(prob, d1, dv1)
    _store_pair(DX, row, active, dx0, dx1)
    if KV:
        _store_pair(DV, row, active, dv0, dv1)


# Query tile, key tile, warps. Backward lists the owned axis first.
_FWD = (32, 32, 8)
_DQ = (32, 32, 8)
_DKV = (16, 32, 8)


def _backward_tiles(sm120):
    # 32-column backward tiles need 112 KiB per block, above SM120's limit.
    return ((32, 16, 8), (16, 16, 8)) if sm120 else (_DQ, _DKV)


class _Flash512(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, starts, ends, scale):
        batch, seq, heads, _ = q.shape
        group = heads // k.shape[2]
        out = torch.empty_like(q)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        m, n, warps = _FWD
        _forward[(triton.cdiv(seq, m), batch * heads)](
            q,
            k,
            v,
            out,
            lse,
            starts,
            seq,
            scale,
            heads,
            group,
            starts is not None,
            m,
            n,
            num_warps=warps,
            num_stages=1,
        )
        ctx.save_for_backward(q, k, v, out, lse, starts, ends)
        ctx.scale = scale
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, out, lse, starts, ends = ctx.saved_tensors
        batch, seq, heads, _ = q.shape
        group = heads // k.shape[2]
        grad = grad.contiguous()
        delta = torch.empty_like(lse)
        # Eight rows keep both halves of O and dO in registers on SM120.
        sm120 = q.is_cuda and torch.cuda.get_device_capability(q.device) == (12, 0)
        rows = 8 if sm120 else 16
        _delta[(triton.cdiv(lse.numel(), rows),)](out, grad, delta, lse.numel(), rows)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        q_tile, kv_tile = _backward_tiles(sm120)
        for kv, dx, (m, n, warps) in ((False, dq, q_tile), (True, dk, kv_tile)):
            _backward[(triton.cdiv(seq, m), batch * dx.shape[2])](
                q,
                k,
                v,
                grad,
                lse,
                delta,
                dx,
                dv,
                starts,
                ends,
                seq,
                ctx.scale,
                heads,
                group,
                starts is not None,
                kv,
                m,
                n,
                num_warps=warps,
                num_stages=1,
            )
        return dq, dk, dv, None, None, None


@nvtx_range("gemma4/attention/global_flash512")
def flash512_attention(query, key, value, cu_seqlens, scale):
    """Return token-major causal attention for validated BF16 inputs and optional packed offsets."""
    q, k, v = (x.transpose(1, 2).contiguous() for x in (query, key, value))
    starts = ends = None
    if cu_seqlens is not None:
        positions = torch.arange(q.shape[0] * q.shape[1], device=q.device, dtype=torch.int32)
        doc = torch.searchsorted(cu_seqlens[1:], positions, right=True, out_int32=True)
        starts, ends = cu_seqlens[doc], cu_seqlens[doc + 1]
    with torch.cuda.device(q.device) if q.is_cuda else torch.device("cpu"):
        return _Flash512.apply(q, k, v, starts, ends, float(scale))
