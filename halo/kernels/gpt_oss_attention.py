"""GPT-OSS packed projections, rotary embeddings and residual RMSNorm."""

import torch
import triton
import triton.language as tl

from halo.kernels.bf16 import round_bf16

# GPT-OSS-20B uses 64 queries and eight key/value heads of width 64.
QKV_WIDTHS = (4096, 512, 512)


@triton.jit
def _rotate_bf16(a, b, c, s):
    # GPT-OSS rounds each product before the BF16 add or subtract.
    ac = round_bf16(a * c[None, :]).to(tl.float32)
    bs = round_bf16(b * s[None, :]).to(tl.float32)
    bc = round_bf16(b * c[None, :]).to(tl.float32)
    ax = round_bf16(a * s[None, :]).to(tl.float32)
    return round_bf16(ac - bs), round_bf16(bc + ax)


@triton.jit(do_not_specialize=["POSITIONS"])
def _rotary_qkv(PACKED, Q, K, V, COS, SIN, POSITIONS, BACKWARD: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    table = row % POSITIONS * 32 + lane
    c = tl.load(COS + table)
    s = tl.load(SIN + table)
    if BACKWARD:
        s = -s.to(tl.float32)
    for i in tl.static_range(2):
        if i == 0:
            plain = Q + row * 4096
            packed = PACKED + row * 5120
        else:
            plain = K + row * 512
            packed = PACKED + row * 5120 + 4096
        idx = tl.arange(0, 64 if i == 0 else 8)[:, None] * 64 + lane[None, :]
        src = plain if BACKWARD else packed
        dst = packed if BACKWARD else plain
        a = tl.load(src + idx).to(tl.float32)
        b = tl.load(src + idx + 32).to(tl.float32)
        if PACKED.dtype.element_ty == tl.bfloat16:
            lo, hi = _rotate_bf16(a, b, c.to(tl.float32), s.to(tl.float32))
        else:
            lo, hi = a * c - b * s, b * c + a * s
        tl.store(dst + idx, lo)
        tl.store(dst + idx + 32, hi)
    v_idx = tl.arange(0, 512)
    v_packed = PACKED + row * 5120 + 4608 + v_idx
    v_plain = V + row * 512 + v_idx
    if BACKWARD:
        tl.store(v_packed, tl.load(v_plain))
    else:
        tl.store(v_plain, tl.load(v_packed))


class RotaryQKV(torch.autograd.Function):
    """Split a dense [B,S,5120] projection, rotate Q and K, and write one packed gradient."""

    @staticmethod
    def forward(ctx, packed, cos, sin):
        batch, seq, _ = packed.shape
        q, k, v = (packed.new_empty((batch, seq, width // 64, 64)) for width in QKV_WIDTHS)
        ctx.save_for_backward(cos, sin)
        _rotary_qkv[(batch * seq,)](packed, q, k, v, cos, sin, cos.numel() // 32, False)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        batch, seq = dq.shape[:2]
        grad = dq.new_empty((batch, seq, sum(QKV_WIDTHS)))
        _rotary_qkv[(batch * seq,)](
            grad, dq.contiguous(), dk.contiguous(), dv.contiguous(), cos, sin, cos.numel() // 32, True
        )
        return grad, None, None


class ProjectQKV(torch.autograd.Function):
    """Use one temporary packed weight instead of retaining one more bank per decoder block."""

    @staticmethod
    def forward(ctx, x, qw, kw, vw, qb, kb, vb):
        ctx.save_for_backward(x, qw, kw, vw)
        return torch.nn.functional.linear(x, torch.cat((qw, kw, vw)), torch.cat((qb, kb, vb)))

    @staticmethod
    def backward(ctx, grad):
        x, qw, kw, vw = ctx.saved_tensors
        rows = grad.flatten(0, 1)
        dx = (rows @ torch.cat((qw, kw, vw))).view_as(x)
        dw = rows.t() @ x.flatten(0, 1)
        return dx, *dw.split(QKV_WIDTHS), *rows.sum(0).split(QKV_WIDTHS)


@triton.jit
def _rotate(X, OUT, row, c, s, HEADS: tl.constexpr, HALF: tl.constexpr):
    i = tl.arange(0, HEADS)[:, None] * (2 * HALF) + tl.arange(0, HALF)[None, :]
    offset = row * (HEADS * 2 * HALF) + i
    a = tl.load(X + offset).to(tl.float32)
    b = tl.load(X + offset + HALF).to(tl.float32)
    lo, hi = _rotate_bf16(a, b, c, s)
    tl.store(OUT + offset, lo)
    tl.store(OUT + offset + HALF, hi)


@triton.jit(do_not_specialize=["rows", "positions"])
def _attention_block(
    X,
    RES,
    W,
    SUM,
    NORM,
    INV,
    DNORM,
    DSUM,
    DX,
    DW,
    Q,
    K,
    COS,
    SIN,
    QQ,
    KK,
    rows,
    positions,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HEADS: tl.constexpr,
    KV: tl.constexpr,
    HALF: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    pid = tl.program_id(0)
    count = tl.num_programs(0)
    if X is not None:
        i = tl.arange(0, BLOCK)
        mask = i < H
        w = tl.load(W + i, mask, other=0).to(tl.float32)
        if BACKWARD:
            dw = tl.full((BLOCK,), 0.0, tl.float32)
    for r in range(pid, rows, count):
        row = r + tl.full((), 0, tl.int64)
        if X is not None:
            idx = row * H + i
            x = tl.load(X + idx, mask, other=0).to(tl.float32)
            if BACKWARD:
                inv = tl.load(INV + row)
                dy = tl.load(DNORM + idx, mask, other=0).to(tl.float32)
                dr = tl.load(DSUM + idx, mask, other=0).to(tl.float32)
                norm = x * inv
                dn = dy * w
                dw += dy * norm
                # The projection is a signed sum, particularly sensitive to cancellation.
                projection = tl.sum((x * dn).to(tl.float64), 0).to(tl.float32) / H
                dx = dn * inv - x * (inv * inv * inv) * projection
                tl.store(DX + idx, round_bf16(round_bf16(dx).to(tl.float32) + dr), mask)
            else:
                res = tl.load(RES + idx, mask, other=0).to(tl.float32)
                summed = round_bf16(x + res)
                tl.store(SUM + idx, summed, mask)
                value = summed.to(tl.float32)
                inv = tl.rsqrt(tl.sum(value * value, 0) / H + eps)
                tl.store(INV + row, inv)
                tl.store(NORM + idx, round_bf16(value * inv * w), mask)
        if Q is not None:
            slot = (row % positions) * HALF + tl.arange(0, HALF)
            c = tl.load(COS + slot).to(tl.float32)
            s = tl.load(SIN + slot).to(tl.float32)
            if BACKWARD:
                s = -s
            _rotate(Q, QQ, row, c, s, HEADS, HALF)
            _rotate(K, KK, row, c, s, KV, HALF)
    if X is not None and BACKWARD:
        tl.store(DW + pid * H + i, dw, mask)


class _AttentionBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps, q, k, cos, sin):
        base = x if x is not None else q
        rows = base.size(0) * base.size(1)
        width = x.size(-1) if x is not None else 1
        heads, kv, half, positions = (
            (1, 1, 1, 1) if q is None else (q.size(2), k.size(2), q.size(-1) // 2, cos.size(0) * cos.size(1))
        )
        ctx.layout = rows, positions, float(eps), width, triton.next_power_of_2(width), heads, kv, half
        summed = norm = inv = qq = kk = None
        if x is not None:
            summed, norm = torch.empty_like(x), torch.empty_like(x)
            inv = x.new_empty(rows, dtype=torch.float32)
        if q is not None:
            qq, kk = torch.empty_like(q), torch.empty_like(k)
        ctx.save_for_backward(summed, weight, inv, cos, sin)
        if rows:
            _attention_block[(rows,)](
                x,
                residual,
                weight,
                summed,
                norm,
                inv,
                None,
                None,
                None,
                None,
                q,
                k,
                cos,
                sin,
                qq,
                kk,
                *ctx.layout,
                False,
                num_warps=8,
            )
        return norm, summed, qq, kk

    @staticmethod
    def backward(ctx, dnorm, dsum, dq, dk):
        summed, weight, inv, cos, sin = ctx.saved_tensors
        rows = ctx.layout[0]
        # Each program accumulates a partial weight gradient across rows.
        groups = min(rows, 512) if summed is not None else rows
        dx = partial = qq = kk = None
        if summed is not None:
            dx = torch.empty_like(summed)
            partial = weight.new_empty((groups, weight.numel()), dtype=torch.float32)
        if dq is not None:
            qq, kk = dq.new_empty(dq.shape), dk.new_empty(dk.shape)
        if rows:
            _attention_block[(groups,)](
                summed,
                None,
                weight,
                None,
                None,
                inv,
                None if dnorm is None else dnorm.contiguous(),
                None if dsum is None else dsum.contiguous(),
                dx,
                partial,
                None if dq is None else dq.contiguous(),
                None if dk is None else dk.contiguous(),
                cos,
                sin,
                qq,
                kk,
                *ctx.layout,
                True,
                num_warps=8,
            )
        dw = None if partial is None else partial.sum(0).to(weight.dtype)
        return dx, dx, dw, None, qq, kk, None, None


def residual_norm_rope(x=None, residual=None, weight=None, eps=1e-5, *, q=None, k=None, cos=None, sin=None):
    """Return norm, residual sum, rotated Q and rotated K. Joint execution requires independent projected Q/K."""
    base = x if x is not None else q
    if base is None or any(t.device != base.device for t in (x, residual, weight, q, k, cos, sin) if t is not None):
        raise ValueError("Expected a residual or projected heads on one device")
    if (x is not None or residual is not None or weight is not None) and (
        x is None
        or x.ndim != 3
        or residual is None
        or residual.shape != x.shape
        or weight is None
        or weight.shape != (x.shape[-1],)
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or not 0 < x.shape[-1] <= 8192
        or not eps > 0
    ):
        raise ValueError("Expected matching [batch, sequence, hidden] activations and a vector scale")
    if any(t is not None for t in (q, k, cos, sin)) and (
        q is None
        or k is None
        or q.ndim != 4
        or k.ndim != 4
        or q.shape[:2] != base.shape[:2]
        or k.shape[:2] != q.shape[:2]
        or q.shape[3] != k.shape[3]
        or q.shape[3] != 64
        or any(d <= 0 or d > 64 or d & (d - 1) for d in (q.size(2), k.size(2)))
        or cos is None
        or sin is None
        or sin.shape != cos.shape
        or cos.ndim != 3
        or cos.shape[0] not in (1, q.shape[0])
        or cos.shape[1:] != (q.size(1), 32)
        or cos.requires_grad
        or sin.requires_grad
    ):
        raise ValueError("Expected 64-wide projected heads and fixed half-width rotary tables")
    if any(t.dtype != torch.bfloat16 for t in (x, residual, q, k, cos, sin) if t is not None):
        raise TypeError("Expected BF16 activations and rotary tables")
    return _AttentionBlock.apply(
        *(t.contiguous() if isinstance(t, torch.Tensor) else t for t in (x, residual, weight, eps, q, k, cos, sin))
    )


def warm_attention_block(device, width, heads, kv, eps):
    """Warm both sides of the projection boundary, including backward and both norm weight dtypes."""
    with torch.inference_mode(False), torch.enable_grad():
        x = torch.zeros(1, 2, width, device=device, dtype=torch.bfloat16, requires_grad=True)
        for dtype in (torch.float32, torch.bfloat16):
            w = torch.ones(width, device=device, dtype=dtype, requires_grad=True)
            y, r, _, _ = residual_norm_rope(x, x, w, eps)
            torch.autograd.grad((y + r).sum(), (x, w))
        q, k = (x.new_zeros((1, 2, n, 64), requires_grad=True) for n in (heads, kv))
        table = x.new_zeros((1, 2, 32))
        _, _, a, b = residual_norm_rope(q=q, k=k, cos=table, sin=table)
        torch.autograd.grad(a.sum() + b.sum(), (q, k))
