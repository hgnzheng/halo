"""Qwen3.5 rectangular FLA input normalization and chunk gate gradients."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.runtime.device_caps import BF16_TARGETS, capability


@triton.jit
def _qkv_tile(Y, R, X, DY, src, dst, rows, BACKWARD: tl.constexpr):
    if BACKWARD:
        y = tl.load(Y + dst).to(tl.float32)
        grad = tl.load(DY + dst).to(tl.float32)
        inv = tl.load(R + rows)
        dot = tl.sum(grad * y, 1)
        tl.store(X + src, grad * inv[:, None] - dot[:, None] * y * inv[:, None])
    else:
        x = tl.load(X + src).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) + 1.0e-6)
        tl.store(R + rows, inv)
        tl.store(Y + dst, x * inv[:, None])


@triton.jit
def gdn_qkv_kernel(X, Q, K, V, QR, KR, DQ, DK, DV, BACKWARD: tl.constexpr):
    # Four programs per token. The value heads occupy two consecutive tiles.
    token = tl.program_id(0)
    tile = tl.program_id(1)
    rows = token * 16 + tl.arange(0, 16)
    lane = tl.arange(0, 128)
    src = token * 8192 + tile * 2048 + tl.arange(0, 16)[:, None] * 128 + lane[None, :]
    dst = rows[:, None] * 128 + lane[None, :]
    if tile == 0:
        _qkv_tile(Q, QR, X, DQ, src, dst, rows, BACKWARD)
    elif tile == 1:
        _qkv_tile(K, KR, X, DK, src, dst, rows, BACKWARD)
    else:
        value = dst + (token + tile - 2) * 2048
        if BACKWARD:
            tl.store(X + src, tl.load(DV + value))
        else:
            tl.store(V + value, tl.load(X + src))


class GdnQkv(torch.autograd.Function):
    """Split a contiguous convolution output and normalize Q/K in one pass. Join the gradients in one pass."""

    @staticmethod
    def forward(ctx, x):
        b, t, d = x.shape
        if not x.is_contiguous() or d != 8192 or not 0 < b * t < 2**18:
            raise ValueError("Expected contiguous [B,T,8192] and a nonempty int32 index range")
        q = x.new_empty(b, t, 16, 128)
        k = torch.empty_like(q)
        v = x.new_empty(b, t, 32, 128)
        qr = x.new_empty(b, t, 16, dtype=torch.float32)
        kr = torch.empty_like(qr)
        gdn_qkv_kernel[(b * t, 4)](x, q, k, v, qr, kr, None, None, None, False, num_warps=4)
        ctx.save_for_backward(q, k, qr, kr)
        return q, k, v

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv):
        q, k, qr, kr = ctx.saved_tensors
        b, t = q.shape[:2]
        dx = q.new_empty(b, t, 8192)
        gdn_qkv_kernel[(b * t, 4)](
            dx,
            q,
            k,
            None,
            qr,
            kr,
            dq.contiguous(),
            dk.contiguous(),
            dv.contiguous(),
            True,
            num_warps=4,
        )
        return dx


def supports_gdn_qkv(x, module):
    return (
        env_flag("HALO_OPT_HF_GDN_FUSION")
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and (module.key_dim, module.value_dim, module.head_k_dim, module.head_v_dim) == (2048, 4096, 128, 128)
        and 0 < x.numel() < 2**31
        and capability(x.device) in BF16_TARGETS
    )


@triton.jit
def gdn_gate_grad_kernel(DG, DWY, A, Log, Bias, DX, Partials):
    # 64 is FLA's chunk size. No reverse scan can cross a batch boundary.
    c = tl.program_id(0)
    h = tl.program_id(1)
    offsets = (c * 64 + tl.arange(0, 64)) * 32 + h
    total = tl.load(DG + offsets).to(tl.float32) + tl.load(DWY + offsets).to(tl.float32)
    grad = tl.cumsum(total, axis=0, reverse=True)
    a = tl.load(A + offsets).to(tl.float32) + tl.load(Bias + h).to(tl.float32)
    decay = -tl.exp(tl.load(Log + h).to(tl.float32))
    sp = tl.where(a > 20.0, a, tl.log(1.0 + tl.exp(tl.minimum(20.0, a))))
    dx = decay * (grad * tl.sigmoid(a))
    tl.store(DX + offsets, dx)
    # FLA sums 32 tokens per partial. A single 64-token reduction changes the
    # FP32 log-decay and bias gradients even when every token gradient matches.
    dst = c * 64 + tl.arange(0, 2) * 32 + h
    tl.store(Partials + dst, tl.sum(tl.reshape(grad * (decay * sp), (2, 32)), 1))
    tl.store(Partials + tl.num_programs(0) * 64 + dst, tl.sum(tl.reshape(dx, (2, 32)), 1))


def gdn_gate_grad(dg, dwy, a, log, bias):
    """Fuse the two gate terms, reverse scan and chain rule. FLA supplies gradients in natural-log units."""
    chunks = a.numel() // (64 * 32)
    dx = torch.empty_like(a)
    partials = a.new_empty(2, chunks * 2, 32, dtype=torch.float32)
    gdn_gate_grad_kernel[(chunks, 32)](dg, dwy, a, log, bias, dx, partials, num_warps=1)
    dlog, dbias = partials.sum(1).unbind()
    return dx, dlog.to(log.dtype), dbias.to(bias.dtype)


def supports_gdn_gate_grad(dg, dwy, a, log, bias):
    return (
        env_flag("HALO_OPT_HF_GDN_FUSION")
        and dg.is_cuda
        and a is not None
        and log is not None
        and bias is not None
        and a.ndim == 3
        and a.shape[-1] == 32
        and a.shape[1] % 64 == 0
        and 0 < a.numel() < 2**31
        and a.shape == dg.shape == dwy.shape
        and log.shape == bias.shape == (32,)
        and dg.dtype == dwy.dtype == torch.float32
        and a.dtype == torch.bfloat16
        and log.dtype in (torch.bfloat16, torch.float32)
        and bias.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() and t.device == a.device for t in (a, dg, dwy, log, bias))
        and capability(a.device) in BF16_TARGETS
    )


def warm_gdn_chunk(module, device):
    x = torch.ones((1, 64, 8192), device=device, dtype=torch.bfloat16, requires_grad=True)
    if not supports_gdn_qkv(x, module):
        return
    outputs = GdnQkv.apply(x)
    torch.autograd.grad(outputs, x, tuple(torch.ones_like(y) for y in outputs))
    a = x.new_zeros(1, 64, 32)
    grad = torch.ones_like(a, dtype=torch.float32)
    for dtype in (torch.float32, torch.bfloat16):
        for bias_dtype in (torch.float32, torch.bfloat16):
            gdn_gate_grad(grad, grad, a, x.new_zeros(32, dtype=dtype), x.new_zeros(32, dtype=bias_dtype))


@triton.jit
def gdn_rectangular_backward(Q, K, V, DO, H, DH, DV, G, DQ, DK, DW, DG, width, BK: tl.constexpr, BV: tl.constexpr):
    """One complete chunk and value head per program. Stream slices of the key dimension through the score tile."""
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    t = tl.arange(0, 64)
    row = chunk * 64 + t
    hv = row * 32 + head
    qk = row * 16 + head // 2
    state = (chunk * 32 + head) * 16384
    gate = tl.load(G + hv).to(tl.float32)
    last = tl.load(G + (chunk * 64 + 63) * 32 + head).to(tl.float32)
    # A runtime bound prevents full unrolling of the value loops. Keep each 32-term reduction intact.
    ds = tl.full((64, 64), 0, tl.float32)
    for i in tl.range(0, width, BV):
        v = i + tl.arange(0, BV)
        off = hv[:, None] * 128 + v[None, :]
        ds = tl.dot(tl.load(DO + off), tl.trans(tl.load(V + off)), ds)
    causal = t[:, None] >= t[None, :]
    decay = tl.exp2(tl.where(causal, gate[:, None] - gate[None, :], 0.0))
    scale: tl.constexpr = 128**-0.5
    scores = (tl.where(causal, ds * decay, 0.0) * scale).to(tl.bfloat16)
    dgq = tl.full((64,), 0, tl.float32)
    dgk = tl.full((64,), 0, tl.float32)
    inner = tl.full((), 0, tl.float32)
    dk_last = tl.full((), 0, tl.float32)
    for j in tl.range(128 // BK, loop_unroll_factor=1):
        k = j * BK + tl.arange(0, BK)
        src = qk[:, None] * 128 + k[None, :]
        dst = hv[:, None] * 128 + k[None, :]
        dq = tl.full((64, BK), 0, tl.float32)
        dw = tl.full((64, BK), 0, tl.float32)
        for i in tl.range(0, width, BV):
            v = i + tl.arange(0, BV)
            off = hv[:, None] * 128 + v[None, :]
            h = tl.load(H + state + k[None, :] * 128 + v[:, None])
            dq = tl.dot(tl.load(DO + off), h, dq)
            dw = tl.dot(tl.load(DV + off), h, dw)
        tl.store(DW + dst, -dw)
        key = tl.load(K + src)
        query = tl.load(Q + src)
        dq = (dq * tl.exp2(gate)[:, None]) * scale + tl.dot(scores, key)
        tl.store(DQ + dst, dq)
        dgq += tl.sum(dq * query.to(tl.float32), 1)
    # Finish dQ and dW before allocating the accumulator for dK.
    for j in tl.range(128 // BK, loop_unroll_factor=1):
        k = j * BK + tl.arange(0, BK)
        src = qk[:, None] * 128 + k[None, :]
        dst = hv[:, None] * 128 + k[None, :]
        dk = tl.full((64, BK), 0, tl.float32)
        for i in tl.range(0, width, BV):
            v = i + tl.arange(0, BV)
            off = hv[:, None] * 128 + v[None, :]
            hoff = state + k[None, :] * 128 + v[:, None]
            dh = tl.load(DH + hoff)
            h = tl.load(H + hoff)
            inner += tl.sum(tl.sum(h.to(tl.float32) * dh.to(tl.float32), 0), 0)
            dk = tl.dot(tl.load(V + off), dh, dk)
        dk *= tl.exp2(last - gate)[:, None]
        key = tl.load(K + src)
        query = tl.load(Q + src)
        dk_last += tl.sum(tl.sum(dk * key.to(tl.float32), 1), 0)
        dk = dk + tl.dot(tl.trans(scores), query)
        tl.store(DK + dst, dk)
        dgk += tl.sum(dk * key.to(tl.float32), 1)
    tl.store(DG + hv, dgq - dgk + tl.where(t == 63, inner * tl.exp2(last) + dk_last, 0.0))


def rectangular_layout(q, k, v, do, h, dh, w, g, dv, scale, state_v_first, cu_seqlens, chunk_size, chunk_indices):
    """Reject a partial final chunk, nonstandard scale, packed input, or a different state layout."""
    b, t = q.shape[:2]
    return (
        chunk_size == 64
        and 0 < b * t < 2**17
        and t % 64 == 0
        and not state_v_first
        and cu_seqlens is None
        and chunk_indices is None
        and (scale is None or (isinstance(scale, (float, int)) and scale == 128**-0.5))
        and w is not None
        and dv is not None
        and q.shape == k.shape == (b, t, 16, 128)
        and v.shape == w.shape == do.shape == dv.shape == (b, t, 32, 128)
        and h.shape == dh.shape == (b, t // 64, 32, 128, 128)
        and g.shape == (b, t, 32)
        and g.dtype == torch.float32
        and g.device == q.device
        and all(x.dtype == torch.bfloat16 and x.device == q.device for x in (q, k, v, do, h, dh, dv, w))
        and all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (q, k, v, do, h, dh, dv, g))
    )


def rectangular_backward(q, k, v, do, h, dh, w, g, dv, scale, state_v_first, cu_seqlens, chunk_size, chunk_indices):
    """Compute the BF16 Qwen adjoint using the same score rounding and group reduction as FLA."""
    b, t = q.shape[:2]
    dq, dk, dw = (torch.empty_like(v, memory_format=torch.contiguous_format) for _ in range(3))
    dg = torch.empty_like(g, memory_format=torch.contiguous_format)
    inputs = (q, k, v, do, h, dh, dv, g)
    gdn_rectangular_backward[(b * (t // 64), 32)](
        *(x.contiguous() for x in inputs),
        dq,
        dk,
        dw,
        dg,
        v.size(-1),
        BK=16,
        BV=32,
        num_warps=2,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return dq.view(b, t, 16, 2, 128).sum(3), dk.view(b, t, 16, 2, 128).sum(3), dw, dg
