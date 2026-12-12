"""Full-vocabulary Gemma loss with fused projection statistics and a bounded backward workspace."""

from functools import cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import tanh

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, mm_fp32


@triton.jit
def _round(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _derivative(z, t, lse, hit, scale, CAP: tl.constexpr):
    dz = _round((tl.exp(z - lse) - hit.to(tl.float32)) * scale)
    if CAP > 0:
        dz = _round(_round(dz * CAP) * (1.0 - t * t)) / CAP
    return dz


@triton.jit(do_not_specialize=["rows", "first"])
def _cached_grad(T, Y, Lse, Scale, Dz, rows, first, V: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # All programs own disjoint tiles, including when Dz aliases T.
    stripe = tl.program_id(2)
    v = first + stripe * V + col
    index = (stripe.to(tl.int64) * tl.num_programs(0) + r) * V + col
    t = tl.load(T + index, r < rows, 0.0).to(tl.float32)
    z = _round(t * CAP) if CAP > 0 else t
    norm = tl.load(Lse + r, r < rows, 0.0)
    hit = v == tl.load(Y + r, r < rows, -1)
    dz = _derivative(z, t, norm, hit, tl.load(Scale), CAP)
    tl.store(Dz + index, tl.where(r < rows, dz, 0.0))


@triton.jit(do_not_specialize=["rows", "first", "pitch"])
def _project_ce(
    X,
    W,
    Y,
    Maximum,
    Total,
    Winner,
    Target,
    Lse,
    Scale,
    Dz,
    rows,
    first,
    pitch,
    H: tl.constexpr,
    V: tl.constexpr,
    CAP: tl.constexpr,
    GRAD: tl.constexpr,
    ACCURACY: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    r = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.program_id(1) * N + tl.arange(0, N)
    # Forward covers every vocabulary stripe. Its first argument gives
    # stripe width, and pitch includes all chunks and any dW padding.
    v = c + first if GRAD else c
    acc = tl.zeros((M, N), tl.float32)
    for start in range(0, H, K):
        k = start + tl.arange(0, K)
        x = tl.load(X + r[:, None] * H + k[None, :], (r[:, None] < rows) & (k[None, :] < H), 0.0)
        w = tl.load(W + v[:, None] * H + k[None, :], (v[:, None] < V) & (k[None, :] < H), 0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    z = _round(acc)
    t = z
    if CAP > 0:
        # Preserve the three BF16 boundaries in the model's head.
        t = _round(tanh(_round(z / CAP)))
        z = _round(t * CAP)
    label = tl.load(Y + r, r < rows, -1)
    hit = v[None, :] == label[:, None]
    if GRAD:
        lse = tl.load(Lse + r, r < rows, 0.0)
        dz = _derivative(z, t, lse[:, None], hit, tl.load(Scale), CAP)
        width = tl.num_programs(1) * N
        tl.store(Dz + r[:, None].to(tl.int64) * width + c[None, :], dz, r[:, None] < rows)
    else:
        if Dz is not None:
            # Keep the BF16 tanh output before multiplication by CAP. Dividing
            # the capped logit by CAP would lose a rounding boundary.
            start = (v // first).to(tl.int64) * pitch * first
            index = r[:, None].to(tl.int64) * first + (start + v % first)[None, :]
            tl.store(Dz + index, t, (r[:, None] < rows) & (v[None, :] < V))
        z = tl.where(v[None, :] < V, z, -float("inf"))
        peak = tl.max(z, 1)
        off = r * tl.cdiv(V, N) + tl.program_id(1)
        tl.store(Maximum + off, peak, r < rows)
        tl.store(Total + off, tl.sum(tl.exp(z - peak[:, None]), 1), r < rows)
        if ACCURACY:
            best = tl.min(tl.where(z == peak[:, None], v[None, :], V), 1)
            tl.store(Winner + off, best, r < rows)
        selected = tl.sum(tl.where(hit, z, 0.0), 1)
        tl.store(Target + r, selected, (r < rows) & (label // N == tl.program_id(1)))


@triton.jit
def _merge_ce(
    Maximum,
    Total,
    Winner,
    Target,
    Lse,
    Loss,
    Correct,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
    ACCURACY: tl.constexpr,
):
    r = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    off = r * GROUPS + i
    m = tl.load(Maximum + off, i < GROUPS, -float("inf"))
    s = tl.load(Total + off, i < GROUPS, 0.0)
    peak = tl.max(m, 0)
    log_sum = tl.log(tl.sum(s * tl.exp(m - peak), 0))
    tl.store(Lse + r, peak + log_sum)
    tl.store(Loss + r, (peak - tl.load(Target + r)) + log_sum)
    if ACCURACY:
        best = tl.min(tl.where(m == peak, i, BLOCK), 0)
        tl.store(Correct + r, tl.load(Winner + r * GROUPS + best))


@triton.jit(do_not_specialize=["rows"])
def _linear_grad(
    A,
    B,
    Out,
    rows,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    DW: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    count = WIDTH if DW else rows
    inner = rows if DW else WIDTH
    out = Out + i[:, None] * H + j[None, :]
    valid = (i[:, None] < count) & (j[None, :] < H)
    acc = tl.zeros((M, N), tl.float32)
    if not DW:
        acc = tl.load(out, valid, 0.0).to(tl.float32)
    for start in range(0, inner, K):
        k = start + tl.arange(0, K)
        addr = k[None, :].to(tl.int64) * WIDTH + i[:, None] if DW else i[:, None].to(tl.int64) * WIDTH + k[None, :]
        a = tl.load(A + addr, (i[:, None] < count) & (k[None, :] < inner), 0.0)
        b = tl.load(B + k[:, None] * H + j[None, :], (k[:, None] < inner) & (j[None, :] < H), 0.0)
        acc = tl.dot(a, b, acc)
    tl.store(out, acc, valid)


def linear_backward(dz, x, weight, dx, dw):
    """Add the current output stripe to FP32 dX and write its disjoint dW rows."""
    rows, width = dz.shape
    h = x.shape[-1]
    if dx is not None:
        _linear_grad[(triton.cdiv(rows, 64), triton.cdiv(h, 128))](dz, weight, dx, rows, h, width, False, 64, 128, 64)
    if dw is not None:
        _linear_grad[(triton.cdiv(width, 64), triton.cdiv(h, 128))](dz, x, dw, rows, h, width, True, 64, 128, 64)


class TiledLinearCE(torch.autograd.Function):
    """Compact rows only. Apply the upstream scalar before BF16 rounding in either backward path."""

    @staticmethod
    def forward(ctx, x, w, y, softcap, mean, accuracy, stripe, cache=False, chunk_rows=0):
        rows, h = x.shape
        v = w.shape[0]
        if not (rows and v and stripe > 0 and stripe % 128 == 0 and v % stripe == 0):
            raise ValueError("Expected nonempty rows and vocabulary stripes aligned to 128")
        if w.shape[1] != h or y.shape != (rows,) or any(not a.is_contiguous() for a in (x, w, y)):
            raise ValueError("Expected contiguous hidden states, head and compact targets")
        if w.dtype != torch.bfloat16 or x.dtype != w.dtype or y.dtype not in (torch.int32, torch.int64):
            raise TypeError("Expected BF16 operands and integer labels")
        if x.device != w.device or y.device != x.device or (softcap is not None and softcap <= 0):
            raise ValueError("Expected colocated operands and a positive softcap")
        torch._assert_async(((y >= 0) & (y < v)).all(), "Target outside the vocabulary")
        groups = triton.cdiv(v, 128)
        chunk = min(rows, chunk_rows or rows)
        peak = x.new_empty((chunk, groups), dtype=torch.float32)
        total = torch.empty_like(peak)
        winner = torch.empty_like(peak, dtype=torch.int32) if accuracy else None
        target = peak.new_empty(chunk)
        lse, loss = peak.new_empty(rows), peak.new_empty(rows)
        best = torch.empty_like(y) if accuracy else None
        pad = -rows % GEMM_ALIGNMENT if chunk_rows and ctx.needs_input_grad[1] else 0
        saved = None
        if cache:
            try:
                saved = x.new_empty((v // stripe, rows + pad, stripe))
            except torch.OutOfMemoryError:
                # Only the cache is optional. Recompute in narrower stripes.
                if stripe > 8192 and v % 8192 == 0:
                    stripe = 8192
        cap = float(softcap or 0)
        for first in range(0, rows, chunk):
            n = min(chunk, rows - first)
            ix = slice(first, first + n)
            _project_ce[(triton.cdiv(n, 64), groups)](
                x[ix],
                w,
                y[ix],
                peak,
                total,
                winner,
                target,
                None,
                None,
                None if saved is None else saved[:, ix],
                n,
                stripe,
                rows + pad,
                h,
                v,
                cap,
                False,
                accuracy,
                64,
                128,
                64,
            )
            _merge_ce[(n,)](
                peak,
                total,
                winner,
                target,
                lse[ix],
                loss[ix],
                None if best is None else best[ix],
                groups,
                triton.next_power_of_2(groups),
                accuracy,
            )
        ctx.save_for_backward(x, w, y, lse, saved)
        ctx.params = cap, mean, stripe, bool(chunk_rows)
        acc = (best == y).float().mean() if accuracy else None
        if accuracy:
            ctx.mark_non_differentiable(acc)
        return loss.mean() if mean else loss.sum(), acc

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, unused):
        x, w, y, lse, saved = ctx.saved_tensors
        cap, mean, width, use_gemm = ctx.params
        rows, h = x.shape
        v = w.shape[0]
        scale = grad.float() / rows if mean else grad.float()
        dx = x.new_zeros(x.shape, dtype=torch.float32) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(w) if ctx.needs_input_grad[1] else None
        # Only dW contracts over the token axis. Pad once after projection,
        # never introducing a synthetic target into the loss or denominator.
        pad = -rows % GEMM_ALIGNMENT if use_gemm and dw is not None else 0
        padded_x = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x
        reuse = saved is not None and not torch._C._autograd._get_current_graph_task_keep_graph()
        block = min(width & -width, 1024)
        if reuse:
            _cached_grad[(rows + pad, width // block, v // width)](
                saved, y, lse, scale, saved, rows, 0, width, cap, block
            )
        else:
            dz = x.new_empty((rows + pad, width))
            if pad and saved is None:
                dz[rows:].zero_()
        for first in range(0, v, width):
            if reuse:
                dz = saved[first // width]
            elif saved is not None:
                _cached_grad[(rows + pad, width // block, 1)](
                    saved[first // width], y, lse, scale, dz, rows, first, width, cap, block
                )
            else:
                _project_ce[(triton.cdiv(rows, 64), width // 128)](
                    x,
                    w,
                    y,
                    None,
                    None,
                    None,
                    None,
                    lse,
                    scale,
                    dz,
                    rows,
                    first,
                    0,
                    h,
                    v,
                    cap,
                    True,
                    False,
                    64,
                    128,
                    64,
                )
            if use_gemm:
                # Accumulate across vocabulary stripes in FP32. Each dW row
                # sees every supervised token in a single matrix product.
                ix = slice(first, first + width)
                if dx is not None:
                    mm_fp32(dz[:rows], w[ix], out=dx)
                if dw is not None:
                    torch.mm(dz.T, padded_x, out=dw[ix])
            else:
                linear_backward(dz, x, w[first:], dx, None if dw is None else dw[first:])
        return None if dx is None else dx.to(x.dtype), dw, None, None, None, None, None, None, None


@cache
@torch.no_grad()
def warm_tiled_ce(device, cap, accuracy, cache=False, *, supervised):
    """Launch one tile per specialization before any rank can enter the backbone."""
    # The supervised path uses torch GEMMs for both linear gradients.
    # A single vocabulary tile suffices for its Triton projection warmup.
    h, v, width = 2816, 262144, 128 if supervised else 8192
    tile = (64, 128, 64)
    x = torch.zeros((2, h), device=device, dtype=torch.bfloat16)
    w = x.new_zeros((width, h))
    y = torch.zeros(2, device=device, dtype=torch.long)
    peak = x.new_zeros((2, v // 128), dtype=torch.float32)
    total = torch.ones_like(peak)
    winner = torch.zeros_like(peak, dtype=torch.int32) if accuracy else None
    target = peak.new_zeros(2)
    lse = torch.empty_like(target)
    _project_ce[(1, 1)](
        x,
        w,
        y,
        peak,
        total,
        winner,
        target,
        None,
        None,
        None,
        2,
        0,
        0,
        h,
        v,
        cap,
        False,
        accuracy,
        *tile,
    )
    _merge_ce[(2,)](
        peak,
        total,
        winner,
        target,
        lse,
        torch.empty_like(target),
        torch.empty_like(y) if accuracy else None,
        v // 128,
        v // 128,
        accuracy,
    )
    if cache:
        stripe = 32768
        saved = x.new_zeros((2, stripe))
        _project_ce[(1, 1)](
            x, w, y, peak, total, winner, target, None, None, saved, 2, stripe, 2, h, v, cap, False, accuracy, *tile
        )
        dz = torch.empty_like(saved)
        _cached_grad[(2, 32, 1)](saved, y, lse, target, dz, 2, 0, stripe, cap, 1024)
        if not supervised:
            _linear_grad[(1, 1)](dz, x, w, 2, h, stripe, True, *tile)
            _linear_grad[(1, 1)](dz, x.new_zeros((stripe, h)), x.float(), 2, h, stripe, False, *tile)
    dz = x.new_zeros((2, width))
    _project_ce[(1, width // 128)](
        x,
        w,
        y,
        None,
        None,
        None,
        None,
        lse,
        target,
        dz,
        2,
        0,
        0,
        h,
        v,
        cap,
        True,
        False,
        *tile,
    )
    if not supervised:
        _linear_grad[(1, 1)](dz, w, x.float(), 2, h, width, False, *tile)
        _linear_grad[(1, 1)](dz, x, w, 2, h, width, True, *tile)
