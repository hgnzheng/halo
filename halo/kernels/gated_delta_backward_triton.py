"""Gated chunk backward with per-chunk, per-value-head ownership."""

import triton
import triton.language as tl


@triton.jit
def _chunk_rows(Cu, Ci, T: tl.constexpr, BT: tl.constexpr, VARLEN: tl.constexpr):
    chunk = tl.program_id(0)
    if VARLEN:
        segment = tl.load(Ci + 2 * chunk).to(tl.int64)
        local = tl.load(Ci + 2 * chunk + 1).to(tl.int64)
        start = tl.load(Cu + segment).to(tl.int64) + local * BT
        end = tl.load(Cu + segment + 1).to(tl.int64)
    else:
        per_batch = tl.cdiv(T, BT)
        start = (chunk // per_batch) * T + (chunk % per_batch) * BT
        end = (chunk // per_batch + 1) * T
    rows = start + tl.arange(0, BT)
    return rows, rows < end, tl.minimum(start + BT, end) - 1


@triton.jit
def _state_offsets(K: tl.constexpr, V: tl.constexpr, BK: tl.constexpr, iv, VF: tl.constexpr, start=0, BV: tl.constexpr = 32):
    kk = start + tl.arange(0, BK)
    vv = iv * BV + tl.arange(0, BV)
    offsets = vv[:, None] * K + kk[None, :] if VF else kk[None, :] * V + vv[:, None]
    return offsets, (vv[:, None] < V) & (kk[None, :] < K)


@triton.jit
def gated_bwd_dq_dw_scores(
    Q,
    Kp,
    Vp,
    Do,
    Hp,
    Dv,
    G,
    Cu,
    Ci,
    Dq,
    Dw,
    Scores,
    Dgq,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    VF: tl.constexpr,
    VARLEN: tl.constexpr,
    USE_DW: tl.constexpr,
    Dh=None,
    Dk=None,
    Dg=None,
):
    rows, valid, last = _chunk_rows(Cu, Ci, T, BT, VARLEN)
    ch = tl.program_id(0)
    head = tl.program_id(1)
    kk = tl.arange(0, BK)
    vv = tl.arange(0, 32)
    state = (ch * HV + head).to(tl.int64) * K * V
    values = (rows[:, None] * HV + head) * V
    ds = tl.full((BT, BT), 0, tl.float32)
    for iv in range(tl.cdiv(V, 32)):
        vm = valid[:, None] & (iv * 32 + vv[None, :] < V)
        do = tl.load(Do + values + iv * 32 + vv[None, :], vm, 0).to(tl.float32)
        v = tl.load(Vp + values + iv * 32 + vv[None, :], vm, 0).to(tl.float32)
        ds = tl.dot(do, tl.trans(v), ds, input_precision="ieee")
    gate = tl.load(G + rows * HV + head, valid, 0).to(tl.float32)
    tt = tl.arange(0, BT)
    causal = (tt[:, None] >= tt[None, :]) & valid[:, None] & valid[None, :]
    # Mask the exponent BEFORE exp2: zero times an overflowing exponential is NaN.
    exponent = tl.where(causal, gate[:, None] - gate[None, :], 0.0)
    ds = tl.where(causal, ds * tl.exp2(exponent), 0.0) * SCALE
    ds = ds.to(Kp.dtype.element_ty)
    if Scores is not None:
        tl.store(Scores + (ch * HV + head).to(tl.int64) * BT * BT + tt[:, None] * BT + tt[None, :], ds)
    qk_offsets = (rows[:, None] * H + head // (HV // H)) * K + kk[None, :]
    km = valid[:, None] & (kk[None, :] < K)
    dq = tl.full((BT, BK), 0, tl.float32)
    for iv in range(tl.cdiv(V, 32)):
        vm = valid[:, None] & (iv * 32 + vv[None, :] < V)
        do = tl.load(Do + values + iv * 32 + vv[None, :], vm, 0).to(tl.float32)
        offsets, sm = _state_offsets(K, V, BK, iv, VF)
        h = tl.load(Hp + state + offsets, sm, 0).to(Do.dtype.element_ty).to(tl.float32)
        dq = tl.dot(do, h, dq, input_precision="ieee")
    dq = dq * tl.exp2(gate)[:, None] * SCALE
    k = tl.load(Kp + qk_offsets, km, 0).to(tl.float32)
    dq = dq + tl.dot(ds.to(tl.float32), k, input_precision="ieee")
    out = (rows[:, None] * HV + head) * K + kk[None, :]
    tl.store(Dq + out, dq, km)
    q = tl.load(Q + qk_offsets, km, 0).to(tl.float32)
    dgq = tl.sum(dq * q, 1)
    if Scores is not None:
        tl.store(Dgq + rows * HV + head, dgq, valid)
    if USE_DW:
        dw = tl.full((BT, BK), 0, tl.float32)
        for iv in range(tl.cdiv(V, 32)):
            vm = valid[:, None] & (iv * 32 + vv[None, :] < V)
            dv = tl.load(Dv + values + iv * 32 + vv[None, :], vm, 0).to(Vp.dtype.element_ty).to(tl.float32)
            offsets, sm = _state_offsets(K, V, BK, iv, VF)
            h = tl.load(Hp + state + offsets, sm, 0).to(Vp.dtype.element_ty).to(tl.float32)
            dw = tl.dot(dv, h, dw, input_precision="ieee")
        tl.store(Dw + out, -dw, km)
    if Scores is None:
        gated_bwd_dk_dg(
            Q, Kp, Vp, Hp, Dh, G, Cu, Ci, ds, dgq, Dk, Dg, T, H, HV, K, V, BT, BK, VF, VARLEN,
            LOCAL_TILES=True,
        )


@triton.jit
def gated_bwd_dk_dg(
    Q,
    Kp,
    Vp,
    Hp,
    Dh,
    G,
    Cu,
    Ci,
    Scores,
    Dgq,
    Dk,
    Dg,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    VF: tl.constexpr,
    VARLEN: tl.constexpr,
    LOCAL_TILES: tl.constexpr = False,
):
    rows, valid, last = _chunk_rows(Cu, Ci, T, BT, VARLEN)
    ch = tl.program_id(0)
    head = tl.program_id(1)
    kk = tl.arange(0, BK)
    vv = tl.arange(0, 32)
    state = (ch * HV + head).to(tl.int64) * K * V
    values = (rows[:, None] * HV + head) * V
    dk = tl.full((BT, BK), 0, tl.float32)
    state_inner = tl.full((), 0, tl.float32)
    for iv in range(tl.cdiv(V, 32)):
        vm = valid[:, None] & (iv * 32 + vv[None, :] < V)
        v = tl.load(Vp + values + iv * 32 + vv[None, :], vm, 0)
        offsets, sm = _state_offsets(K, V, BK, iv, VF)
        dh = tl.load(Dh + state + offsets, sm, 0).to(tl.float32)
        h = tl.load(Hp + state + offsets, sm, 0).to(tl.float32)
        state_inner += tl.sum(tl.sum(h * dh, 0), 0)
        dk = tl.dot(v.to(tl.float32), dh.to(Vp.dtype.element_ty).to(tl.float32), dk, input_precision="ieee")
    gate = tl.load(G + rows * HV + head, valid, 0).to(tl.float32)
    glast = tl.load(G + last * HV + head).to(tl.float32)
    dk *= tl.exp2(tl.where(valid, glast - gate, 0.0))[:, None]
    km = valid[:, None] & (kk[None, :] < K)
    qk_offsets = (rows[:, None] * H + head // (HV // H)) * K + kk[None, :]
    k = tl.load(Kp + qk_offsets, km, 0).to(tl.float32)
    q = tl.load(Q + qk_offsets, km, 0).to(tl.float32)
    dlast = state_inner * tl.exp2(glast) + tl.sum(tl.sum(dk * k, 1), 0)
    if LOCAL_TILES:
        ds = Scores
        dgq = Dgq
    else:
        tt = tl.arange(0, BT)
        ds = tl.load(Scores + (ch * HV + head).to(tl.int64) * BT * BT + tt[:, None] * BT + tt[None, :])
        dgq = tl.load(Dgq + rows * HV + head, valid, 0)
    dk = dk + tl.dot(tl.trans(ds.to(tl.float32)), q, input_precision="ieee")
    dg = dgq - tl.sum(dk * k, 1)
    dg += tl.where(rows == last, dlast, 0.0)
    tl.store(Dk + (rows[:, None] * HV + head) * K + kk[None, :], dk, km)
    tl.store(Dg + rows * HV + head, dg, valid)


@triton.jit
def gated_bwd_dq_dw_scores_bf16(
    Q,
    Kp,
    Vp,
    Do,
    Hp,
    Dv,
    G,
    Cu,
    Ci,
    Dq,
    Dw,
    Scores,
    Dgq,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    SCALE: tl.constexpr,
    VF: tl.constexpr,
    VARLEN: tl.constexpr,
    USE_DW: tl.constexpr,
    Dh=None,
    Dk=None,
    Dg=None,
):
    """BF16 MMAv2 Tensor-Core / FP32-state variant (launch with num_warps=2 to prevent Hopper WGMMA)."""
    rows, valid, last = _chunk_rows(Cu, Ci, T, BT, VARLEN)
    ch = tl.program_id(0)
    head = tl.program_id(1)
    vv = tl.arange(0, 16)
    state = (ch * HV + head).to(tl.int64) * K * V
    values = (rows[:, None] * HV + head) * V
    ds = tl.full((BT, BT), 0, tl.float32)
    for iv in range(tl.cdiv(V, 16)):
        vm = valid[:, None] & (iv * 16 + vv[None, :] < V)
        do = tl.load(Do + values + iv * 16 + vv[None, :], vm, 0).to(tl.bfloat16)
        v = tl.load(Vp + values + iv * 16 + vv[None, :], vm, 0).to(tl.bfloat16)
        ds = tl.dot(do, tl.trans(v), ds, out_dtype=tl.float32)
    gate = tl.load(G + rows * HV + head, valid, 0).to(tl.float32)
    tt = tl.arange(0, BT)
    causal = (tt[:, None] >= tt[None, :]) & valid[:, None] & valid[None, :]
    exponent = tl.where(causal, gate[:, None] - gate[None, :], 0.0)
    ds = tl.where(causal, ds * tl.exp2(exponent), 0.0) * SCALE
    ds = ds.to(Kp.dtype.element_ty)
    if Scores is not None:
        tl.store(Scores + (ch * HV + head).to(tl.int64) * BT * BT + tt[:, None] * BT + tt[None, :], ds)
    # Keep a single rounded score tile resident and stream narrow key slices.
    # Reuse each state load for both the query and WY gradients.
    dgq = tl.full((BT,), 0, tl.float32)
    for block in tl.range(tl.cdiv(K, BK), loop_unroll_factor=1):
        kk = block * BK + tl.arange(0, BK)
        qk_offsets = (rows[:, None] * H + head // (HV // H)) * K + kk[None, :]
        km = valid[:, None] & (kk[None, :] < K)
        dq = tl.full((BT, BK), 0, tl.float32)
        dw = tl.full((BT, BK), 0, tl.float32)
        for iv in range(tl.cdiv(V, 16)):
            vm = valid[:, None] & (iv * 16 + vv[None, :] < V)
            offset = values + iv * 16 + vv[None, :]
            do = tl.load(Do + offset, vm, 0).to(tl.bfloat16)
            offsets, sm = _state_offsets(K, V, BK, iv, VF, block * BK, 16)
            h = tl.load(Hp + state + offsets, sm, 0).to(tl.bfloat16)
            dq = tl.dot(do, h, dq, out_dtype=tl.float32)
            if USE_DW:
                dv = tl.load(Dv + offset, vm, 0).to(tl.bfloat16)
                dw = tl.dot(dv, h, dw, out_dtype=tl.float32)
        out = (rows[:, None] * HV + head) * K + kk[None, :]
        if USE_DW:
            tl.store(Dw + out, -dw, km)
        dq = dq * tl.exp2(gate)[:, None] * SCALE
        k = tl.load(Kp + qk_offsets, km, 0).to(tl.bfloat16)
        dq = dq + tl.dot(ds.to(tl.bfloat16), k, out_dtype=tl.float32)
        tl.store(Dq + out, dq, km)
        q = tl.load(Q + qk_offsets, km, 0).to(tl.float32)
        dgq += tl.sum(dq * q, 1)
    if Scores is not None:
        tl.store(Dgq + rows * HV + head, dgq, valid)
    if Scores is None:
        gated_bwd_dk_dg_bf16(
            Q, Kp, Vp, Hp, Dh, G, Cu, Ci, ds, dgq, Dk, Dg, T, H, HV, K, V, BT, BK, VF, VARLEN,
            LOCAL_TILES=True,
        )


@triton.jit
def gated_bwd_dk_dg_bf16(
    Q,
    Kp,
    Vp,
    Hp,
    Dh,
    G,
    Cu,
    Ci,
    Scores,
    Dgq,
    Dk,
    Dg,
    T: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    VF: tl.constexpr,
    VARLEN: tl.constexpr,
    LOCAL_TILES: tl.constexpr = False,
):
    """BF16 MMAv2 Tensor-Core / FP32-state variant (launch with num_warps=2 to prevent Hopper WGMMA)."""
    rows, valid, last = _chunk_rows(Cu, Ci, T, BT, VARLEN)
    ch = tl.program_id(0)
    head = tl.program_id(1)
    vv = tl.arange(0, 16)
    state = (ch * HV + head).to(tl.int64) * K * V
    values = (rows[:, None] * HV + head) * V
    gate = tl.load(G + rows * HV + head, valid, 0).to(tl.float32)
    glast = tl.load(G + last * HV + head).to(tl.float32)
    if LOCAL_TILES:
        ds = Scores
        dgq = Dgq
    else:
        tt = tl.arange(0, BT)
        ds = tl.load(Scores + (ch * HV + head).to(tl.int64) * BT * BT + tt[:, None] * BT + tt[None, :])
        dgq = tl.load(Dgq + rows * HV + head, valid, 0)
    state_inner = tl.full((), 0, tl.float32)
    dk_last = tl.full((), 0, tl.float32)
    dgk = tl.full((BT,), 0, tl.float32)
    for block in tl.range(tl.cdiv(K, BK), loop_unroll_factor=1):
        kk = block * BK + tl.arange(0, BK)
        dk = tl.full((BT, BK), 0, tl.float32)
        for iv in range(tl.cdiv(V, 16)):
            vm = valid[:, None] & (iv * 16 + vv[None, :] < V)
            v = tl.load(Vp + values + iv * 16 + vv[None, :], vm, 0)
            offsets, sm = _state_offsets(K, V, BK, iv, VF, block * BK, 16)
            dh = tl.load(Dh + state + offsets, sm, 0).to(tl.float32)
            h = tl.load(Hp + state + offsets, sm, 0).to(tl.float32)
            state_inner += tl.sum(tl.sum(h * dh, 0), 0)
            dk = tl.dot(v.to(tl.bfloat16), dh.to(tl.bfloat16), dk, out_dtype=tl.float32)
        dk *= tl.exp2(tl.where(valid, glast - gate, 0.0))[:, None]
        km = valid[:, None] & (kk[None, :] < K)
        qk_offsets = (rows[:, None] * H + head // (HV // H)) * K + kk[None, :]
        k = tl.load(Kp + qk_offsets, km, 0).to(tl.float32)
        q = tl.load(Q + qk_offsets, km, 0).to(tl.bfloat16)
        dk_last += tl.sum(tl.sum(dk * k, 1), 0)
        dk = dk + tl.dot(tl.trans(ds.to(tl.bfloat16)), q, out_dtype=tl.float32)
        dgk += tl.sum(dk * k, 1)
        tl.store(Dk + (rows[:, None] * HV + head) * K + kk[None, :], dk, km)
    dg = dgq - dgk + tl.where(rows == last, state_inner * tl.exp2(glast) + dk_last, 0.0)
    tl.store(Dg + rows * HV + head, dg, valid)
