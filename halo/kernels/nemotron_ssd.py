"""Persistent Mamba-2 boundary scan and chunk-parallel output rows. Each group owns its B/C adjoints."""

from functools import cache, lru_cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag, nemotron_ssd_precision
from halo.kernels.nemotron_discretization import discretize, sum_adjoints
from halo.kernels.nemotron_graph import CHUNK, profile_events, run_island, timed
from halo.kernels.nemotron_precision import INTERPRET, bf16, fp32
from halo.kernels.tensor_memo import TensorMemo

ROWS = 64
GROUP_ROWS = 32
HEAD_ROWS = 16
# A process-wide JIT constant also fixes the arithmetic used by captured CUDA graphs.
_PRECISION = nemotron_ssd_precision()
_IEEE = tl.constexpr(_PRECISION != "tf32")
_COMPENSATED_BF16 = tl.constexpr(_PRECISION == "compensated_bf16")


@triton.jit
def _seg_add(x, flag, y, reset):
    return tl.where(reset != 0, y, x + y), flag | reset


@triton.jit
def _documents(Id, Doc, length, chunks, C: tl.constexpr, PACKED: tl.constexpr):
    c, row = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, C)
    t = c * C + lane
    reset = t == 0
    if PACKED:
        ids = Id + row * length
        cur = tl.load(ids + t, t < length, 0)
        prev = tl.load(ids + t - 1, (t < length) & (t > 0), 0)
        reset = reset | ((t < length) & (cur != prev))
    seg = tl.cumsum(reset.to(tl.int32), 0)
    tl.store(Doc + (row * chunks + c) * C + lane, tl.where(reset, -1 - seg, seg))


@triton.jit
def _metadata(Gate, Doc, Prefix, Left, Right, Rho, length, chunks, H: tl.constexpr, C: tl.constexpr):
    c, bh = tl.program_id(0), tl.program_id(1)
    row, h = bh // H, bh % H
    lane = tl.arange(0, C)
    t = c * C + lane
    addr = (row * length + t) * H + h
    gate = tl.load(Gate + addr, t < length, 0)
    encoded = tl.load(Doc + (row * chunks + c) * C + lane)
    reset = encoded < 0
    seg = tl.where(reset, -1 - encoded, encoded)
    prefix, _ = tl.associative_scan((gate, reset.to(tl.int32)), 0, _seg_add)
    end = tl.sum(tl.where(lane == C - 1, prefix, 0), 0)
    last = tl.max(seg, 0)
    # The signed ordinal marks document starts, including starts on chunk boundaries.
    p = (bh * chunks + c) * C + lane
    tl.store(Prefix + p, prefix)
    tl.store(Left + p, tl.where(seg == 0, tl.exp(prefix), 0.0))
    tl.store(Right + p, tl.exp(tl.where(seg == last, end - prefix, -float("inf"))))
    tl.store(Rho + bh * chunks + c, tl.where(last == 0, tl.exp(end), 0.0))


@triton.jit
def _tf32(a):
    # Round once before the TF32 instruction (including in the host interpreter).
    bits = a.to(tl.float32).to(tl.uint32, bitcast=True)
    rounded = (bits + 4095 + ((bits >> 13) & 1)) & 0xFFFFE000
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _bf16_dot(a, b, acc=None):
    if INTERPRET:
        # The interpreter stores BF16 as uint16. Widen losslessly before NumPy matmul.
        af, bf = fp32(a), fp32(b)
        if acc is None:
            return tl.dot(af, bf, input_precision="ieee", out_dtype=tl.float32)
        return tl.dot(af, bf, acc, input_precision="ieee", out_dtype=tl.float32)
    if acc is None:
        return tl.dot(a, b, out_dtype=tl.float32)
    return tl.dot(a, b, acc, out_dtype=tl.float32)


@triton.jit
def _split_bf16(x):
    # Compensated BF16 split: x0 = RN_BF16(x), x1 = RN_BF16(x - float(x0)).
    xf = fp32(x)
    x0 = bf16(xf)
    x1 = bf16(xf - fp32(x0))
    return x0, x1


@triton.jit
def _product(a, b, COMPENSATED: tl.constexpr = False):
    if a.dtype == tl.bfloat16 and b.dtype == tl.bfloat16:
        return _bf16_dot(a, b)
    if COMPENSATED:
        if a.dtype == tl.bfloat16:
            b0, b1 = _split_bf16(b)
            return _bf16_dot(a, b0, _bf16_dot(a, b1))
        if b.dtype == tl.bfloat16:
            a0, a1 = _split_bf16(a)
            return _bf16_dot(a0, b, _bf16_dot(a1, b))
        a0, a1 = _split_bf16(a)
        b0, b1 = _split_bf16(b)
        residual = _bf16_dot(a0, b1, _bf16_dot(a1, b0))
        return _bf16_dot(a0, b0, residual)
    if _IEEE:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), input_precision="ieee", out_dtype=tl.float32)
    return tl.dot(_tf32(a), _tf32(b), input_precision="tf32", out_dtype=tl.float32)


@triton.jit(do_not_specialize=["length", "chunks"], do_not_specialize_on_alignment=["length", "chunks"])
def fused_chunk_state_pass(
    Key,
    Val,
    Scale,
    Rho,
    S,
    length,
    chunks,
    H: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    REVERSE: tl.constexpr,
):
    bh = tl.program_id(0)
    row, h = bh // H, bh % H
    group = h // (H // G)
    # Two 32-row dots share the value load. Larger dots can lower to
    # TF32 instructions on SM100 even when the input precision is IEEE.
    kk = tl.program_id(1) * (2 * BK) + tl.arange(0, BK)
    vv = tl.program_id(2) * BV + tl.arange(0, BV)
    base = S + kk[:, None] * V + vv[None, :]
    lo = tl.full((BK, BV), 0, tl.float32)
    hi = tl.full((BK, BV), 0, tl.float32)
    # Forward stores s[c] and advances to s[c+1]. Reverse stores d_local[c]
    # (= d_s[c+1]) and adds the row contribution C.T @ (left * dY) to d_s[c].
    # The terminal update in either direction has no consumer.
    first = chunks - 1 if REVERSE else 0
    start = base + (bh * chunks + first).to(tl.int64) * K * V
    tl.store(start, lo)
    tl.store(start + BK * V, hi)
    T: tl.constexpr = 32 if _IEEE else C
    for step in tl.range(chunks - 1, num_stages=1):
        c = chunks - step - 1 if REVERSE else step
        slot = bh * chunks + c
        a = tl.full((BK, BV), 0, tl.float32)
        b = tl.full((BK, BV), 0, tl.float32)
        for i in tl.range(C // T, num_stages=1, loop_unroll_factor=1):
            lane = i * T + tl.arange(0, T)
            t = c * C + lane
            offset = row * length + t
            addr = Key + (offset * G + group)[:, None] * K + kk[None, :]
            k0 = tl.load(addr, t[:, None] < length, 0)
            k1 = tl.load(addr + BK, t[:, None] < length, 0)
            val = tl.load(Val + (offset * H + h)[:, None] * V + vv[None, :], t[:, None] < length, 0)
            # Metadata masks all but the last (reverse: first continuing)
            # document and sets rho to zero on any reset, including lane zero.
            v = val * tl.load(Scale + slot * C + lane)[:, None]
            if T == C:
                a = _product(tl.trans(k0), v)
                b = _product(tl.trans(k1), v)
            else:
                a = tl.dot(tl.trans(k0.to(tl.float32)), v, a, input_precision="ieee")
                b = tl.dot(tl.trans(k1.to(tl.float32)), v, b, input_precision="ieee")
        # Keep the carry out of the dot accumulator. Round the local product first.
        decay = tl.load(Rho + slot)
        if INTERPRET:
            lo = lo * decay + a
            hi = hi * decay + b
        else:
            lo = tl.fma(lo, tl.broadcast_to(decay, BK, BV), a)
            hi = tl.fma(hi, tl.broadcast_to(decay, BK, BV), b)
        dest = slot - 1 if REVERSE else slot + 1
        out = base + dest.to(tl.int64) * K * V
        tl.store(out, lo)
        tl.store(out + BK * V, hi)


@triton.jit
def _ordinal(Seg, offsets):
    encoded = tl.load(Seg + offsets)
    return tl.where(encoded < 0, -encoded - 1, encoded)


@triton.jit
def _tile(X, row, t, length, banks: tl.constexpr, bank, width: tl.constexpr):
    return tl.load(
        X + ((row * length + t) * banks + bank)[:, None] * width + tl.arange(0, width)[None, :], t[:, None] < length, 0
    )


@triton.jit
def _key_columns(X, row, t, length, G: tl.constexpr, group, K: tl.constexpr, columns):
    return tl.load(X + ((row * length + t) * G + group)[:, None] * K + columns[None, :], t[:, None] < length, 0)


@triton.jit
def _chunk_rows(
    Q,
    Key,
    Val,
    Grad,
    S,
    Prefix,
    Seg,
    Edge,
    Out,
    Scalar,
    length,
    chunks,
    H: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    OP: tl.constexpr,
    BK: tl.constexpr,
    COMPENSATED: tl.constexpr = False,
):
    # Y and dV have one writer per head. dC and dB have one writer per group.
    tile, bank_row = tl.program_id(0), tl.program_id(1)
    c, sub = tile // (C // R), tile % (C // R)
    grouped: tl.constexpr = OP == "dq" or OP == "dk"
    transpose: tl.constexpr = OP == "dk" or OP == "dv"
    if grouped:
        row, group = bank_row // G, bank_row % G
        first = group * (H // G)
        count: tl.constexpr = H // G
        acc_group = tl.full((R, BK), 0, tl.float32)
    else:
        row, first = bank_row // H, bank_row % H
        group = first // (H // G)
        count: tl.constexpr = 1
    columns = tl.program_id(2) * BK + tl.arange(0, BK)
    lane = sub * R + tl.arange(0, R)
    t = c * C + lane
    for j in tl.range(count, disable_licm=True):
        h = first + j
        slot = (row * H + h) * chunks + c
        meta = slot * C
        p = tl.load(Prefix + meta + lane)
        seg = _ordinal(Seg, (row * chunks + c) * C + lane)
        edge = tl.load(Edge + meta + lane)
        state = tl.load(S + slot.to(tl.int64) * K * V + columns[:, None] * V + tl.arange(0, V)[None, :])
        if OP == "y":
            a = _tile(Q, row, t, length, G, group, K)
            acc = _product(a, state, COMPENSATED) * edge[:, None]
        elif OP == "dv":
            a = _tile(Key, row, t, length, G, group, K)
            acc = _product(a, state, COMPENSATED) * edge[:, None]
        elif OP == "dq":
            a = _tile(Grad, row, t, length, H, h, V)
            acc = _product(a * edge[:, None], tl.trans(state), COMPENSATED)
        else:
            a = _tile(Val, row, t, length, H, h, V)
            acc = _product(a * edge[:, None], tl.trans(state), COMPENSATED)
        # Split only the output rows. Keep each reduction and its BF16
        # rounding points intact, including the diagonal 64-column tile.
        step: tl.constexpr = R if grouped else 64
        diagonal = (sub * R) // step
        start = diagonal if transpose else 0
        stop = C // step if transpose else diagonal + 1
        for other in tl.range(start, stop, disable_licm=True):
            ll = other * step + tl.arange(0, step)
            s = c * C + ll
            pp = tl.load(Prefix + meta + ll)
            ss = _ordinal(Seg, (row * chunks + c) * C + ll)
            if transpose:
                diff = pp[None, :] - p[:, None]
                keep = ll[None, :] >= lane[:, None]
            else:
                diff = p[:, None] - pp[None, :]
                keep = lane[:, None] >= ll[None, :]
            decay = tl.exp(tl.where(keep & (seg[:, None] == ss[None, :]), diff, -float("inf")))
            if OP == "y":
                b = _tile(Key, row, s, length, G, group, K)
                v = _tile(Val, row, s, length, H, h, V)
            elif OP == "dv":
                b = _tile(Q, row, s, length, G, group, K)
                v = _tile(Grad, row, s, length, H, h, V)
            elif OP == "dq":
                b = _tile(Val, row, s, length, H, h, V)
                v = _key_columns(Key, row, s, length, G, group, K, columns)
            else:
                b = _tile(Grad, row, s, length, H, h, V)
                v = _key_columns(Q, row, s, length, G, group, K, columns)
            acc += _product(_product(a, tl.trans(b), COMPENSATED) * decay, v, COMPENSATED)
        if grouped:
            if OP == "dq":
                original = _key_columns(Q, row, t, length, G, group, K, columns)
            else:
                original = _key_columns(Key, row, t, length, G, group, K, columns)
            tl.store(
                Scalar + (slot * (K // BK) + tl.program_id(2)) * C + lane, tl.sum(acc * original.to(tl.float32), 1)
            )
            acc_group += acc
        else:
            tl.store(
                Out + ((row * length + t) * H + h)[:, None] * V + tl.arange(0, V)[None, :], acc, t[:, None] < length
            )
    if grouped:
        if Out.dtype.element_ty == tl.bfloat16:
            acc_group = bf16(acc_group)
        tl.store(
            Out + ((row * length + t) * G + group)[:, None] * K + columns[None, :], acc_group, t[:, None] < length
        )


@triton.jit
def _gate_grad(
    S,
    DS,
    QScalar,
    KScalar,
    Seg,
    DG,
    length,
    chunks,
    H: tl.constexpr,
    SIZE: tl.constexpr,
    C: tl.constexpr,
    PARTS: tl.constexpr,
):
    c, bh = tl.program_id(0), tl.program_id(1)
    slot = bh * chunks + c
    i = tl.arange(0, SIZE)
    end_state = tl.load(S + (slot + 1).to(tl.int64) * SIZE + i, c + 1 < chunks, 0)
    adj = tl.load(DS + slot.to(tl.int64) * SIZE + i)
    seed = tl.sum(end_state * adj, 0)
    # Scan physically reversed addresses so the noncommutative combine always runs forwards.
    rev = C - 1 - tl.arange(0, C)
    starts = tl.load(Seg + (bh // H * chunks + c) * C + rev) < 0
    z = tl.where(rev == C - 1, seed, 0.0)
    for part in tl.static_range(PARTS):
        addr = (slot * PARTS + part) * C + rev
        z += tl.load(QScalar + addr) - tl.load(KScalar + addr)
    dg, _ = tl.associative_scan((tl.where(starts, 0.0, z), starts.to(tl.int32)), 0, _seg_add)
    t = c * C + rev
    tl.store(DG + ((bh // H * length + t) * H + bh % H), dg, t < length)


@triton.jit
def _delta_residual(
    X,
    Grad,
    DV,
    DG,
    Delta,
    A,
    D,
    DX,
    DDelta,
    DA,
    DD,
    length,
    H: tl.constexpr,
    V: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SX2: tl.constexpr,
    SX3: tl.constexpr,
    R: tl.constexpr,
):
    block, bh = tl.program_id(0), tl.program_id(1)
    row, h = bh // H, bh % H
    t = block * R + tl.arange(0, R)
    v = tl.arange(0, V)
    p = (row * length + t) * H + h
    addr = p[:, None] * V + v[None, :]
    keep = t < length
    x = tl.load(X + row * SX0 + t[:, None] * SX1 + h * SX2 + v[None, :] * SX3, keep[:, None], 0).to(tl.float32)
    grad = tl.load(Grad + addr, keep[:, None], 0)
    dv = tl.load(DV + addr, keep[:, None], 0)
    dg = tl.load(DG + p, keep, 0)
    delta = tl.load(Delta + p, keep, 0)
    dx = dv * delta[:, None] + grad * tl.load(D + h).to(tl.float32)
    tl.store(DX + addr, bf16(dx) if DX.dtype.element_ty == tl.bfloat16 else dx, keep[:, None])
    tl.store(DDelta + p, tl.sum(dv * x, 1) + dg * tl.load(A + h).to(tl.float32), keep)
    part = bh * tl.cdiv(length, R) + block
    tl.store(DA + part, tl.sum(dg * delta, 0))
    tl.store(DD + part, tl.sum(tl.sum(grad * x, 1), 0))


def _prepare(x, dt, a, bias, softplus, limits, ids):
    if bias is None:
        delta = dt  # ProjectionConv already applied bias, softplus and limits.
    else:
        raw = dt + bias.to(dt.dtype)
        delta = torch.nn.functional.softplus(raw) if softplus else raw
        delta = delta.clamp(*limits).float().contiguous()
    if bias is None and env_flag("HALO_NEMOTRON_PACKED_CONV") and x.shape[-2:] == (64, 64):
        v, g = discretize(x, delta, a)
    else:
        v = (x * delta.unsqueeze(-1)).contiguous()
        g = (a.float() * delta).contiguous()
    batch, length, heads = dt.shape
    chunks = triton.cdiv(length, CHUNK)
    p = g.new_empty(batch * heads, chunks, CHUNK)
    left, right = torch.empty_like(p), torch.empty_like(p)
    rho = g.new_empty(batch * heads, chunks)
    _metadata[(chunks, batch * heads)](g, ids, p, left, right, rho, length, chunks, heads, CHUNK, num_warps=4)
    return v, delta, (p, ids, left, right, rho)


def _states(k, v, meta, reverse):
    batch, length, heads, width = v.shape
    groups, keys = k.shape[-2:]
    _, _, left, right, rho = meta
    chunks = rho.shape[1]
    states = v.new_empty((batch * heads, chunks, keys, width), dtype=torch.float32)
    bk, bv = min(keys // 2, 32), min(width, 64)
    if not bk or keys % (2 * bk) or width % bv:
        raise ValueError("SSD boundary tiles must cover whole state and channel dimensions")
    fused_chunk_state_pass[(batch * heads, keys // (2 * bk), width // bv)](
        k,
        v,
        left if reverse else right,
        rho,
        states,
        length,
        chunks,
        heads,
        groups,
        keys,
        width,
        CHUNK,
        bk,
        bv,
        reverse,
        num_warps=8,
        num_stages=1,
    )
    return states


def warm_state_pass(device):
    """Warm both directions at Lightning's per-head dimensions before any graph capture."""
    keys = torch.zeros((1, 2 * CHUNK, 8, 128), dtype=torch.bfloat16, device=device)
    values = torch.zeros((1, 2 * CHUNK, 64, 64), dtype=torch.float32, device=device)
    edge = values.new_zeros((64, 2, CHUNK))
    meta = None, None, edge, edge, values.new_zeros((64, 2))
    for reverse in (False, True):
        _states(keys, values, meta, reverse)


@cache
def _supports_compensated_bf16(device):
    if not _COMPENSATED_BF16:
        return False
    return device.type != "cuda" or torch.cuda.get_device_capability(device) >= (8, 0)


@cache
def _head_rows(device):
    # SM100/103 already fit two blocks by register count. Preserve their
    # tensor-core lowering. The interpreter exercises the smaller tile.
    if device.type == "cuda" and torch.cuda.get_device_capability(device) not in ((9, 0), (12, 0)):
        return ROWS
    return HEAD_ROWS


def _rows(op, q, k, v, grad, states, meta, scalar=None):
    batch, length, heads, width = v.shape
    groups, keys = k.shape[-2:]
    p, seg, left, right, rho = meta
    chunks = rho.shape[1]
    grouped = op in ("dq", "dk")
    out = torch.empty_like(q if grouped else v)
    bk = min(64, keys) if grouped else keys
    # dQ and dK hold both a per-head and a per-group accumulator. Smaller
    # tiles keep them in registers without narrowing the IEEE products.
    rows = GROUP_ROWS if grouped else _head_rows(v.device) if q.dtype == k.dtype == torch.bfloat16 else ROWS
    _chunk_rows[(chunks * (CHUNK // rows), batch * (groups if grouped else heads), keys // bk)](
        q,
        k,
        v,
        grad,
        states,
        p,
        seg,
        right if op in ("dk", "dv") else left,
        out,
        scalar,
        length,
        chunks,
        heads,
        groups,
        keys,
        width,
        CHUNK,
        rows,
        op,
        bk,
        _supports_compensated_bf16(v.device),
        num_warps=8,
        num_stages=1,
    )
    return out


def _forward(x, dt, a, k, q, d, bias, ids, softplus, limits, state=None):
    v, _, meta = _prepare(x, dt, a, bias, softplus, limits, ids)
    if state is None:
        state = timed("state", _states, k, v, meta, False)
    y = _rows("y", q, k, v, None, state, meta)
    return torch.addcmul(y, x, d.float()[:, None]), state


def _backward_core(x, dt, a, k, q, bias, ids, grad, state, softplus, limits):
    v, delta, meta = _prepare(x, dt, a, bias, softplus, limits, ids)
    if state is None:
        state = _states(k, v, meta, False)
    ds = _states(q, grad, meta, True)
    parts = triton.cdiv(k.shape[-1], 64)
    qs = meta[0].new_empty((*meta[0].shape[:2], parts, CHUNK))
    ks = torch.empty_like(qs)
    dq = _rows("dq", q, k, v, grad, state, meta, qs)
    dk = _rows("dk", q, k, v, grad, ds, meta, ks)
    dv = _rows("dv", q, k, v, grad, ds, meta)
    batch, length, heads, width = x.shape
    chunks = ds.shape[1]
    dg = torch.empty_like(delta)
    _gate_grad[(chunks, batch * heads)](
        state, ds, qs, ks, meta[1], dg, length, chunks, heads, k.shape[-1] * width, CHUNK, parts, num_warps=4
    )
    return delta, dv, dg, dk, dq


def _island(fn, operands, constants):
    if operands[0].is_cuda and profile_events.get() is None:
        return run_island(fn, operands, constants)
    return fn(*operands, *constants)


class GroupedSSD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, a, k, q, d, bias, ids, softplus, limits, slot):
        cached = slot.get("state") if slot is not None else None
        limits = tuple(limits)
        if cached is None:
            out, state = _island(_forward, (x, dt, a, k, q, d, bias, ids), (softplus, limits))
        else:
            out, state = _forward(x, dt, a, k, q, d, bias, ids, softplus, limits, cached)
        if slot is not None and cached is None:
            slot["state"] = state
        ctx.softplus, ctx.limits = softplus, limits
        ctx.save_for_backward(x, dt, a, k, q, d, bias, ids, state if slot is not None else None)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, dt, a, k, q, d, bias, ids, state = ctx.saved_tensors
        grad = grad.contiguous()
        values = (x, dt, a, k, q, bias, ids, grad, state)
        delta, dv, dg, dk, dq = _island(_backward_core, values, (ctx.softplus, ctx.limits))
        batch, length, heads, width = x.shape
        blocks = triton.cdiv(length, 32)
        dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        ddelta = torch.empty_like(delta)
        da_parts = delta.new_empty(batch, heads, blocks)
        dd_parts = torch.empty_like(da_parts)
        _delta_residual[(blocks, batch * heads)](
            x,
            grad,
            dv,
            dg,
            delta,
            a.contiguous(),
            d.contiguous(),
            dx,
            ddelta,
            da_parts,
            dd_parts,
            length,
            heads,
            width,
            *x.stride(),
            32,
            num_warps=4,
        )
        if bias is None and env_flag("HALO_NEMOTRON_PACKED_CONV") and heads == 64 and a.dtype == torch.float32:
            da, dd = sum_adjoints(da_parts, dd_parts, d)
        else:
            da, dd = da_parts.sum((0, 2)), dd_parts.sum((0, 2))
        if bias is None:
            return dx, ddelta, da.to(a.dtype), dk, dq, dd.to(d.dtype), None, None, None, None, None
        # Preserve the upstream add, softplus, clamp and their BF16 rounding points.
        with torch.enable_grad():
            t = dt.detach().requires_grad_()
            b = bias.detach().requires_grad_()
            raw = t + b.to(t.dtype)
            smooth = torch.nn.functional.softplus(raw) if ctx.softplus else raw
            ddt, db = torch.autograd.grad(smooth.clamp(*ctx.limits), (t, b), ddelta)
        return dx.to(x.dtype), ddt, da.to(a.dtype), dk, dq, dd.to(d.dtype), db, None, None, None, None


def document_tensor(ids, like=None):
    source = ids if ids is not None else like
    batch, length = source.shape[:2]
    chunks = triton.cdiv(length, CHUNK)
    doc = torch.empty((batch, chunks, CHUNK), device=source.device, dtype=torch.int32)
    _documents[(chunks, batch)](
        ids.contiguous() if ids is not None else None, doc, length, chunks, CHUNK, ids is not None, num_warps=4
    )
    return doc


@lru_cache(maxsize=1)
def _memo():
    return TensorMemo(document_tensor)


def tiled_chunk_scan(x, dt, A, B, C, D, dt_bias, dt_softplus, dt_limit, seq_idx, slot=None):
    ids = _memo()(seq_idx) if x.is_cuda and seq_idx is not None else document_tensor(seq_idx, x)
    return GroupedSSD.apply(x, dt, A, B.contiguous(), C.contiguous(), D, dt_bias, ids, dt_softplus, dt_limit, slot)
