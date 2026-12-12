"""Attention over the small axis of completed residual blocks and the current partial block.

The value and the key are the same unweighted RMS-normalized state. A token's entire
bank fits in a CTA. Forward saves the softmax weights and one reciprocal RMS per block.
"""

import torch
import triton
import triton.language as tl

from halo.kernels import inkling_mini


@triton.jit
def _copy_prefix(
    Inv, Values, InvOut, ValuesOut, K: tl.constexpr, D: tl.constexpr, CAP: tl.constexpr, TILE: tl.constexpr
):
    # Both branches use the same cache capacity and store the prefix starting at block zero.
    row = tl.program_id(0).to(tl.int64)
    slot = (row // K) * CAP + row % K
    c = tl.arange(0, TILE)
    value = tl.load(Values + slot * D + c, c < D, 0.0)
    tl.store(ValuesOut + slot * D + c, value, c < D)
    tl.store(InvOut + slot, tl.load(Inv + slot))


def copy_residual_prefix(inv, values, inv_out, values_out, count):
    if count:
        rows = inv.numel() // inv.shape[-1]
        d = values.shape[-1]
        _copy_prefix[(rows * count,)](
            inv, values, inv_out, values_out, count, d, inv.shape[-1], triton.next_power_of_2(d)
        )


@triton.jit
def _inverse(
    X,
    INVERSE,
    VALUES,
    K: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    XT: tl.constexpr,
    XK: tl.constexpr,
    IT: tl.constexpr,
    IK: tl.constexpr,
    STORE_VALUES: tl.constexpr,
    VT: tl.constexpr,
    VK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, WIDTH)
    x = tl.load(X + (row // K) * XT + (row % K) * XK + d, d < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
    tl.store(INVERSE + (row // K) * IT + (row % K) * IK, inv)
    if STORE_VALUES:
        tl.store(VALUES + (row // K) * VT + (row % K) * VK + d, x * inv, d < D)


def block_inverse(block, eps, out=None, values_out=None):
    """Write each reciprocal RMS and, optionally, the FP32 normalized row into its cache slot."""
    k, d = block.shape[-2:]
    if out is None:
        out = torch.empty(block.shape[:-1], device=block.device, dtype=torch.float32)
    if out.shape != block.shape[:-1] or out.device != block.device or out.dtype != torch.float32:
        raise ValueError("invalid output for per-block reciprocal RMS")
    if values_out is not None and (
        values_out.shape != block.shape
        or values_out.device != block.device
        or values_out.dtype != torch.float32
        or values_out.stride(-1) != 1
    ):
        raise ValueError("expected FP32 normalized rows with a contiguous feature axis")
    if out.numel():
        # For the single-row training graph, a slice of the completed blocks
        # flattens to a strided view even when the token stride exceeds K * D.
        rows = block.reshape(-1, k, d)
        if rows.stride(-1) != 1:
            rows = rows.contiguous()
        dest = out.view(-1, k)
        values = values_out.view(-1, k, d) if values_out is not None else rows
        _inverse[(out.numel(),)](
            rows,
            dest,
            values,
            k,
            d,
            triton.next_power_of_2(d),
            eps,
            rows.stride(0),
            rows.stride(1),
            *dest.stride(),
            values_out is not None,
            values.stride(0),
            values.stride(1),
        )
    return out


@triton.jit
def _bank_slice(
    BLOCK,
    PARTIAL,
    token,
    k,
    d,
    K: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    part_scale,
):
    off = (token * BT + k * BS)[:, None] + d[None, :]
    done = tl.load(BLOCK + off, (k[:, None] < K - 1) & (d[None, :] < D), 0).to(tl.float32)
    part = tl.load(PARTIAL + token * PT + d, d < D, 0).to(tl.float32)
    return tl.where(k[:, None] == K - 1, (part * part_scale)[None, :], done)


@triton.jit
def _normalized_slice(
    BLOCK,
    PARTIAL,
    token,
    k,
    d,
    ri,
    K: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    VALUES: tl.constexpr,
):
    if VALUES:
        part_scale = tl.sum(tl.where(k == K - 1, ri, 0), 0)
        return _bank_slice(BLOCK, PARTIAL, token, k, d, K, D, BT, BS, PT, part_scale)
    return _bank_slice(BLOCK, PARTIAL, token, k, d, K, D, BT, BS, PT, 1.0) * ri[:, None]


@triton.jit
def _load_bank(
    BLOCK,
    PARTIAL,
    INVERSE,
    token,
    k,
    d,
    K: tl.constexpr,
    D: tl.constexpr,
    EPS: tl.constexpr,
    CACHED: tl.constexpr,
    VALUES: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    IT: tl.constexpr,
    IK: tl.constexpr,
):
    if CACHED:
        part = tl.load(PARTIAL + token * PT + d, d < D, 0).to(tl.float32)
        part_inv = tl.rsqrt(tl.sum(part * part, 0) / D + EPS)
        ri = tl.load(INVERSE + token * IT + k * IK, k < K - 1, 0)
        ri = tl.where(k == K - 1, part_inv, ri)
        if VALUES:
            return _bank_slice(BLOCK, PARTIAL, token, k, d, K, D, BT, BS, PT, part_inv), ri
    x = _bank_slice(BLOCK, PARTIAL, token, k, d, K, D, BT, BS, PT, 1.0)
    if not CACHED:
        ri = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
    return x * ri[:, None], ri


@triton.jit
def _mm_round(x, BF16: tl.constexpr):
    if BF16:
        return x.to(tl.bfloat16).to(tl.float32)
    return x


@triton.jit
def _read(
    BLOCK,
    PARTIAL,
    QUERY,
    INVERSE,
    Y,
    WEIGHTS,
    K: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    CACHED: tl.constexpr,
    VALUES: tl.constexpr,
    BF16: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    IT: tl.constexpr,
    IK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    d = tl.arange(0, WIDTH)
    state, ri = _load_bank(BLOCK, PARTIAL, INVERSE, token, k, d, K, D, EPS, CACHED, VALUES, BT, BS, PT, IT, IK)
    if tl.program_id(1) == 0:
        tl.store(WEIGHTS + (token * (Q + 1) + Q) * K + k, ri, k < K)
    operand = _mm_round(state, BF16)
    for j in tl.static_range(GROUP):
        q = tl.program_id(1) * GROUP + j
        query = tl.load(QUERY + q * D + d, d < D, 0).to(tl.float32)
        score = tl.sum(operand * _mm_round(query, BF16)[None, :], 1)
        score = _mm_round(_mm_round(score, BF16) * SCALE, BF16)
        score = tl.where(k < K, score, -float("inf"))
        exp = tl.exp(score - tl.max(score, 0))
        w = exp / tl.sum(exp, 0)
        y = tl.sum(_mm_round(w, BF16)[:, None] * operand, 0)
        tl.store(Y + (token * Q + q) * D + d, y, d < D)
        tl.store(WEIGHTS + (token * (Q + 1) + q) * K + k, w, k < K)


@triton.jit
def _residual_scores(
    Block,
    Partial,
    Query,
    Inv,
    Weights,
    Scores,
    K: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    CACHED: tl.constexpr,
    VALUES: tl.constexpr,
    BF16: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    IT: tl.constexpr,
    IK: tl.constexpr,
):
    # A CTA holds one hidden row. Large banks no longer require a register tile of K x WIDTH.
    token, k, group = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    d = tl.arange(0, WIDTH)
    if k == K - 1:
        x = tl.load(Partial + token * PT + d, d < D, 0).to(tl.float32)
        ri = tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        state = x * ri
    else:
        x = tl.load(Block + token * BT + k * BS + d, d < D, 0).to(tl.float32)
        ri = tl.load(Inv + token * IT + k * IK) if CACHED else tl.rsqrt(tl.sum(x * x, 0) / D + EPS)
        state = x if VALUES else x * ri
    if group == 0:
        tl.store(Weights + (token * (Q + 1) + Q) * K + k, ri)
    operand = _mm_round(state, BF16)
    for j in tl.static_range(GROUP):
        q = group * GROUP + j
        query = tl.load(Query + q * D + d, d < D, 0).to(tl.float32)
        score = _mm_round(_mm_round(tl.sum(operand * _mm_round(query, BF16), 0), BF16) * SCALE, BF16)
        tl.store(Scores + (token * Q + q) * K + k, score)


@triton.jit
def _residual_values(
    Block,
    Partial,
    Scores,
    Y,
    Weights,
    K: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    BF16: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
):
    token, tile, group = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    k = tl.arange(0, BK)
    d = tile * BD + tl.arange(0, BD)
    inv = tl.load(Weights + (token * (Q + 1) + Q) * K + k, k < K, 0)
    state = _normalized_slice(Block, Partial, token, k, d, inv, K, D, BT, BS, PT, VALUES)
    z = _mm_round(state, BF16)
    for j in tl.static_range(GROUP):
        q = group * GROUP + j
        scores = tl.load(Scores + (token * Q + q) * K + k, k < K, -float("inf"))
        exp = tl.exp(scores - tl.max(scores, 0))
        w = exp / tl.sum(exp, 0)
        y = tl.sum(_mm_round(w, BF16)[:, None] * z, 0)
        tl.store(Y + (token * Q + q) * D + d, y, d < D)
        if tile == 0:
            tl.store(Weights + (token * (Q + 1) + q) * K + k, w, k < K)


@triton.jit
def _accumulate_rows(
    dx, delta, k, K: tl.constexpr, Q: tl.constexpr, BLOCK_DTYPE: tl.constexpr, PART_DTYPE: tl.constexpr
):
    if Q == 48:
        # The twelve input edges round each contribution separately.
        bgrad = delta.to(BLOCK_DTYPE).to(tl.float32)
        pgrad = delta.to(PART_DTYPE).to(tl.float32)
        db_acc = (dx + bgrad).to(BLOCK_DTYPE).to(tl.float32)
        dp_acc = (dx + pgrad).to(PART_DTYPE).to(tl.float32)
        return tl.where(k[:, None] < K - 1, db_acc, dp_acc)
    return delta


@triton.jit
def _bank_vjp(
    BLOCK,
    PARTIAL,
    QUERY,
    WEIGHTS,
    DY,
    DB,
    DP,
    DS,
    K: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    CACHED: tl.constexpr,
    VALUES: tl.constexpr,
    BF16: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    IT: tl.constexpr,
    IK: tl.constexpr,
    DYT: tl.constexpr,
    DYQ: tl.constexpr,
    DYD: tl.constexpr,
    PHASE: tl.constexpr = 0,
):
    # The per-token backward for larger banks tiles the hidden axis while
    # forming score gradients, then tiles the block axis while differentiating
    # RMS. Each token owns its small Q*K scratch; no inter-CTA reduction.
    token = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    inv = tl.load(WEIGHTS + (token * (Q + 1) + Q) * K + k, k < K, 0)
    qstart = tl.program_id(1) if PHASE == 1 else 0
    qend = qstart + 1 if PHASE == 1 else (0 if PHASE == 2 else Q)
    for q in range(qstart, qend):
        dw = tl.full((BK,), 0, tl.float32)
        for chunk in range(tl.cdiv(D, 256)):
            d = chunk * 256 + tl.arange(0, 256)
            state = _normalized_slice(BLOCK, PARTIAL, token, k, d, inv, K, D, BT, BS, PT, VALUES)
            z = _mm_round(state, BF16)
            dy = tl.load(DY + token * DYT + q * DYQ + d * DYD, d < D, 0).to(tl.float32)
            dw += tl.sum(dy[None, :] * z, 1)
        dw = _mm_round(dw, BF16)
        w = tl.load(WEIGHTS + (token * (Q + 1) + q) * K + k, k < K, 0)
        ds = _mm_round(_mm_round(w * (dw - tl.sum(w * dw, 0)), BF16) * SCALE, BF16)
        tl.store(DS + (token * Q + q) * K + k, ds, k < K)
    if PHASE == 0:
        tl.debug_barrier()
    d = tl.arange(0, WIDTH)
    start = tl.program_id(1) if PHASE == 2 else 0
    end = start + 1 if PHASE == 2 else (0 if PHASE == 1 else tl.cdiv(K, 2))
    for tile in range(start, end):
        rows = tile * 2 + tl.arange(0, 2)
        ri = tl.load(WEIGHTS + (token * (Q + 1) + Q) * K + rows, rows < K, 0)
        state = _normalized_slice(BLOCK, PARTIAL, token, rows, d, ri, K, D, BT, BS, PT, VALUES)
        dx = tl.full((2, WIDTH), 0, tl.float32)
        for group_idx in range(Q // GROUP):
            group = Q // GROUP - 1 - group_idx
            dk = tl.full((2, WIDTH), 0, tl.float32)
            dv = tl.full((2, WIDTH), 0, tl.float32)
            for j in tl.static_range(GROUP):
                q = group * GROUP + j
                ds = tl.load(DS + (token * Q + q) * K + rows, rows < K, 0)
                query = tl.load(QUERY + q * D + d, d < D, 0).to(tl.float32)
                w = tl.load(WEIGHTS + (token * (Q + 1) + q) * K + rows, rows < K, 0)
                dy = tl.load(DY + token * DYT + q * DYQ + d * DYD, d < D, 0).to(tl.float32)
                dk += ds[:, None] * _mm_round(query, BF16)[None, :]
                dv += _mm_round(w, BF16)[:, None] * dy[None, :]
            dz = _mm_round(dk, BF16) + _mm_round(dv, BF16)
            delta = ri[:, None] * (dz - state * (tl.sum(dz * state, 1) / D)[:, None])
            dx = _accumulate_rows(dx, delta, rows, K, Q, DB.dtype.element_ty, PARTIAL.dtype.element_ty)
        off = (token * (K - 1) + rows)[:, None] * D + d[None, :]
        tl.store(DB + off, dx, (rows[:, None] < K - 1) & (d[None, :] < D))
        if tile == (K - 1) // 2:
            dp = tl.sum(tl.where(rows[:, None] == K - 1, dx, 0), 0)
            tl.store(DP + token * D + d, dp, d < D)


@triton.jit
def _read_vjp(
    BLOCK,
    PARTIAL,
    QUERY,
    WEIGHTS,
    DY,
    DB,
    DP,
    DQ,
    K: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    EPS: tl.constexpr,
    SCALE: tl.constexpr,
    CACHED: tl.constexpr,
    VALUES: tl.constexpr,
    BF16: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    PT: tl.constexpr,
    IT: tl.constexpr,
    IK: tl.constexpr,
    QUERY_GRAD: tl.constexpr,
    DYT: tl.constexpr,
    DYQ: tl.constexpr,
    DYD: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    d = tl.arange(0, WIDTH)
    # Forward stored the reciprocal RMS for every row, including the
    # unfinished block. Reuse it without a second reduction over D.
    ri = tl.load(WEIGHTS + (token * (Q + 1) + Q) * K + k, k < K, 0)
    state = _normalized_slice(BLOCK, PARTIAL, token, k, d, ri, K, D, BT, BS, PT, VALUES)
    operand = _mm_round(state, BF16)
    dx = tl.full((BK, WIDTH), 0, tl.float32)
    # The hoisted table consists of twelve independent four-query readers.
    # Each reader keeps its original matmul and RMS gradient cast boundaries.
    for group_idx in range(Q // GROUP):
        group = Q // GROUP - 1 - group_idx
        dv = tl.full((BK, WIDTH), 0, tl.float32)
        dk = tl.full((BK, WIDTH), 0, tl.float32)
        for j in tl.static_range(GROUP):
            q = group * GROUP + j
            query = tl.load(QUERY + q * D + d, d < D, 0).to(tl.float32)
            dy = tl.load(DY + token * DYT + q * DYQ + d * DYD, d < D, 0).to(tl.float32)
            w = tl.load(WEIGHTS + (token * (Q + 1) + q) * K + k, k < K, 0)
            dw = _mm_round(tl.sum(dy[None, :] * operand, 1), BF16)
            ds = w * (dw - tl.sum(dw * w, 0))
            ds = _mm_round(_mm_round(ds, BF16) * SCALE, BF16)
            dk += ds[:, None] * _mm_round(query, BF16)[None, :]
            dv += _mm_round(w, BF16)[:, None] * dy[None, :]
            if QUERY_GRAD:
                dq = tl.sum(ds[:, None] * operand, 0)
                tl.store(DQ + (token * Q + q) * D + d, dq, d < D)
        dz = _mm_round(dk, BF16) + _mm_round(dv, BF16)
        delta = ri[:, None] * (dz - state * (tl.sum(dz * state, 1) / D)[:, None])
        dx = _accumulate_rows(dx, delta, k, K, Q, DB.dtype.element_ty, PARTIAL.dtype.element_ty)
    if K > 1:
        off = (token * (K - 1) + k)[:, None] * D + d[None, :]
        tl.store(DB + off, dx, (k[:, None] < K - 1) & (d[None, :] < D))
    dp = tl.sum(tl.where(k[:, None] == K - 1, dx, 0), 0)
    tl.store(DP + token * D + d, dp, d < D)


class _ResidualRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block, partial, queries, eps, inverse, normalized, bf16):
        queries = queries.contiguous()
        q, d = queries.shape
        k = block.size(-2) + 1
        n = partial.numel() // d
        cached_values = normalized is not None and k > 1
        # The completed rows come exclusively from the normalized cache when present.
        source = normalized if cached_values else block
        block_rows = source.reshape(n, k - 1, d)
        part_rows = partial.reshape(n, d)
        if block_rows.stride(-1) != 1:
            block_rows = block_rows.contiguous()
        if part_rows.stride(-1) != 1:
            part_rows = part_rows.contiguous()
        cached = inverse is not None and k > 1
        inv_rows = inverse.reshape(n, k - 1) if cached else None
        dtype = torch.bfloat16 if bf16 else torch.float32
        y = partial.new_empty((*partial.shape[:-1], q, d), dtype=dtype)
        weights = partial.new_empty((n, q + 1, k), dtype=torch.float32)
        group = 4 if q == 48 else q
        args = (
            k,
            q,
            d,
            triton.next_power_of_2(k),
            triton.next_power_of_2(d),
            group,
            eps,
            d**-0.5,
            cached,
            cached_values,
            bf16,
            block_rows.stride(0),
            block_rows.stride(1),
            part_rows.stride(0),
            *(inv_rows.stride() if cached else (0, 0)),
        )
        # An empty completed bank has a null data pointer. K == 1 uses only partial.
        if k > 4 and d >= 1024 and inkling_mini.options.w13_residual_tiled:
            scores = weights.new_empty((n, q, k))
            _residual_scores[(n, k, q // group)](
                block_rows,
                part_rows,
                queries,
                inv_rows if cached else part_rows,
                weights,
                scores,
                k,
                q,
                d,
                triton.next_power_of_2(d),
                group,
                eps,
                d**-0.5,
                cached,
                cached_values,
                bf16,
                block_rows.stride(0),
                block_rows.stride(1),
                part_rows.stride(0),
                *(inv_rows.stride() if cached else (0, 0)),
                num_warps=4,
                enable_fp_fusion=False,
            )
            _residual_values[(n, triton.cdiv(d, 256), q // group)](
                block_rows,
                part_rows,
                scores,
                y,
                weights,
                k,
                q,
                d,
                triton.next_power_of_2(k),
                256,
                group,
                cached_values,
                bf16,
                block_rows.stride(0),
                block_rows.stride(1),
                part_rows.stride(0),
                num_warps=4,
                enable_fp_fusion=False,
            )
        else:
            _read[(n, q // group)](
                block_rows if k > 1 else part_rows,
                part_rows,
                queries,
                inv_rows if cached else part_rows,
                y,
                weights,
                *args,
                num_warps=8,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(block_rows, part_rows, queries, weights)
        ctx.block_dtype = block.dtype
        ctx.block_shape, ctx.partial_shape = block.shape, partial.shape
        ctx.kernel_args = args
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        block, partial, queries, weights = ctx.saved_tensors
        n, _, k = weights.shape
        q = queries.size(0)
        d = partial.size(-1)
        db = torch.empty(block.shape, dtype=ctx.block_dtype, device=block.device)
        dp = torch.empty_like(partial, memory_format=torch.contiguous_format)
        # Queries on the competition LoRA path are frozen. For trainable queries,
        # reduce independent token contributions deterministically.
        need_query = ctx.needs_input_grad[2]
        dq_rows = torch.empty((n, q, d), device=partial.device, dtype=torch.float32) if need_query else dp
        grad = dy.reshape(n, q, d)
        if k > 4 and not need_query:
            ds = weights.new_empty((n, q, k))
            launches = (
                (((n, q), 1), ((n, triton.cdiv(k, 2)), 2))
                if (inkling_mini.options.w13_residual_tiled and d >= 1024)
                else (((n,), 0),)
            )
            for grid, phase in launches:
                _bank_vjp[grid](
                    block,
                    partial,
                    queries,
                    weights,
                    grad,
                    db,
                    dp,
                    ds,
                    *ctx.kernel_args,
                    *grad.stride(),
                    phase,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
        else:
            _read_vjp[(n,)](
                block if k > 1 else partial,
                partial,
                queries,
                weights,
                grad,
                db if k > 1 else dp,
                dp,
                dq_rows,
                *ctx.kernel_args,
                need_query,
                *grad.stride(),
                num_warps=8,
                enable_fp_fusion=False,
            )
        dq = dq_rows.sum(0) if need_query else None
        if need_query and dy.dtype == torch.bfloat16:
            dq = dq.to(torch.bfloat16)
        return db.view(ctx.block_shape), dp.view(ctx.partial_shape), dq, None, None, None, None


def residual_read(block, partial, queries, eps, inverse=None, normalized=None):
    """Return [..., Q, D] in the output dtype of the original autocast matmul."""
    q, d = queries.shape
    if (
        q not in (1, 3, 4, 48)
        or block.size(-2) >= 32
        or partial.shape != (*block.shape[:-2], d)
        or block.size(-1) != d
        or not partial.numel()
    ):
        raise ValueError("unsupported residual reader layout")
    if inverse is not None and (
        inverse.shape != block.shape[:-1] or inverse.dtype != torch.float32 or inverse.device != block.device
    ):
        raise ValueError("expected a per-block FP32 reciprocal RMS")
    if normalized is not None and (
        inverse is None
        or normalized.shape != block.shape
        or normalized.device != block.device
        or normalized.dtype != torch.float32
    ):
        raise ValueError("cached FP32 normalized rows require their per-block reciprocal RMS")
    device = partial.device.type
    amp = torch.is_autocast_enabled(device)
    if amp and torch.get_autocast_dtype(device) != torch.bfloat16:
        raise ValueError("the residual reader supports BF16 autocast")
    return _ResidualRead.apply(block, partial, queries, eps, inverse, normalized, amp)
