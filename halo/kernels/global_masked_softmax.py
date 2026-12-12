"""Fused masked softmax + bf16/fp16 cast for wide-head global matmul attention.

Replaces eager scale/mask/softmax/cast with single Triton forward and backward kernels that
avoid materializing fp32 score intermediates across attention layers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.env import env_flag
from halo.kernels.fp32_matmul import bmm_fp32


def fused_global_softmax_enabled() -> bool:
    return env_flag("HALO_OPT_FUSED_GLOBAL_SOFTMAX", True)


@triton.jit(
    do_not_specialize=["n_rows", "q_len", "kv_len", "scale", "mask_stride_b", "mask_stride_h", "mask_stride_q"],
    do_not_specialize_on_alignment=["mask_ptr"],
)
def _fused_masked_softmax_fwd_kernel(
    scores_ptr,
    probs_ptr,
    mask_ptr,
    row_has_any_ptr,
    n_rows,
    q_len,
    kv_len,
    heads_per_batch,
    scale,
    mask_stride_b,
    mask_stride_h,
    mask_stride_q,
    IS_CAUSAL: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OUT_IS_BF16: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    q_idx = row % q_len
    bh_idx = row // q_len
    b_idx = bh_idx // heads_per_batch
    h_idx = bh_idx % heads_per_batch

    row_scores_ptr = scores_ptr + row * kv_len
    row_probs_ptr = probs_ptr + row * kv_len
    if HAS_MASK:
        row_mask_ptr = mask_ptr + b_idx * mask_stride_b + h_idx * mask_stride_h + q_idx * mask_stride_q

    # Pass 1: online max and sum(exp(s - m)) in fp32
    m = -float("inf")
    denom = 0.0
    col_limit = tl.minimum(q_idx + 1, kv_len) if IS_CAUSAL else kv_len
    for start in range(0, col_limit, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_bounds = cols < kv_len
        if IS_CAUSAL:
            allowed = cols < col_limit
        elif HAS_MASK:
            allowed = in_bounds & (tl.load(row_mask_ptr + cols, mask=in_bounds, other=0) != 0)
        else:
            allowed = in_bounds
        s = tl.load(row_scores_ptr + cols, mask=allowed, other=-float("inf")).to(tl.float32) * scale
        s = tl.where(allowed, s, -float("inf"))
        block_m = tl.max(s, axis=0)
        new_m = tl.maximum(m, block_m)
        # Guard against (-inf) - (-inf) = NaN when no entries are allowed yet.
        alpha = tl.where(m > -float("inf"), libdevice.exp(m - new_m), 0.0)
        p_exp = tl.where(allowed, libdevice.exp(s - new_m), 0.0)
        denom = denom * alpha + tl.sum(p_exp, axis=0)
        m = new_m

    has_any = denom > 0.0
    tl.store(row_has_any_ptr + row, has_any.to(tl.uint8))
    safe_denom = tl.where(has_any, denom, 1.0)
    fallback = 1.0 / kv_len

    # Pass 2: write probabilities directly in out_dtype using exact IEEE expf / div + RTNE rounding
    for start in range(0, col_limit, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_bounds = cols < kv_len
        if IS_CAUSAL:
            allowed = cols < col_limit
        elif HAS_MASK:
            allowed = in_bounds & (tl.load(row_mask_ptr + cols, mask=in_bounds, other=0) != 0)
        else:
            allowed = in_bounds
        s = tl.load(row_scores_ptr + cols, mask=allowed, other=-float("inf")).to(tl.float32) * scale
        p = tl.where(has_any, tl.where(allowed, tl.div_rn(libdevice.exp(s - m), safe_denom), 0.0), fallback)
        if OUT_IS_BF16:  # noqa: SIM108 - Triton constexpr branch
            p = p.to(tl.bfloat16, fp_downcast_rounding="rtne")
        else:
            p = p.to(tl.float16)
        tl.store(row_probs_ptr + cols, p, mask=in_bounds)
    if IS_CAUSAL:
        zero_start = tl.cdiv(col_limit, BLOCK_N) * BLOCK_N
        zero_vec = tl.zeros((BLOCK_N,), dtype=tl.bfloat16 if OUT_IS_BF16 else tl.float16)
        for start in range(zero_start, kv_len, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            tl.store(row_probs_ptr + cols, zero_vec, mask=cols < kv_len)


@triton.jit(do_not_specialize=["n_rows", "q_len", "kv_len", "scale"])
def _fused_softmax_bwd_kernel(
    probs_ptr,
    grad_probs_ptr,
    grad_scores_ptr,
    row_has_any_ptr,
    n_rows,
    q_len,
    kv_len,
    scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    q_idx = row % q_len
    row_p = probs_ptr + row * kv_len
    row_dp = grad_probs_ptr + row * kv_len
    row_ds = grad_scores_ptr + row * kv_len

    # All-masked rows (e.g. padding queries with no allowed keys) received masked_fill(finfo.min)
    # in the eager reference, so their gradient w.r.t. scores is identically zero.
    has_any = tl.load(row_has_any_ptr + row) != 0
    if not has_any:
        for start in range(0, kv_len, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            in_bounds = cols < kv_len
            tl.store(row_ds + cols, 0.0, mask=in_bounds)
        return

    col_limit = tl.minimum(q_idx + 1, kv_len) if IS_CAUSAL else kv_len
    dot = 0.0
    sum_p = 0.0
    for start in range(0, col_limit, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_bounds = cols < col_limit
        p = tl.load(row_p + cols, mask=in_bounds, other=0.0).to(tl.float32)
        dp = tl.load(row_dp + cols, mask=in_bounds, other=0.0).to(tl.float32)
        dot += tl.sum(p * dp, axis=0)
        sum_p += tl.sum(p, axis=0)

    # Renormalize bf16/fp16 stored probabilities to sum to 1 in fp32 so a constant upstream
    # gradient produces an identically zero score gradient (eliminating bf16 row-sum drift).
    inv_sum_p = tl.where(sum_p > 0.0, 1.0 / sum_p, 0.0)
    dot_norm = dot * inv_sum_p
    for start in range(0, col_limit, BLOCK_N):
        cols = start + tl.arange(0, BLOCK_N)
        in_bounds = cols < kv_len
        active = cols < col_limit
        p = tl.load(row_p + cols, mask=active, other=0.0).to(tl.float32)
        dp = tl.load(row_dp + cols, mask=active, other=0.0).to(tl.float32)
        ds = tl.where(active, (p * inv_sum_p) * (dp - dot_norm) * scale, 0.0)
        tl.store(row_ds + cols, ds, mask=in_bounds)
    if IS_CAUSAL:
        zero_start = tl.cdiv(col_limit, BLOCK_N) * BLOCK_N
        for start in range(zero_start, kv_len, BLOCK_N):
            cols = start + tl.arange(0, BLOCK_N)
            tl.store(row_ds + cols, 0.0, mask=cols < kv_len)


def _choose_block_n(kv_len: int) -> int:
    if kv_len <= 1024:
        return max(128, triton.next_power_of_2(kv_len))
    return 1024


class _FusedMaskedSoftmaxCast(torch.autograd.Function):
    """Fused scaled masked softmax returning ``out_dtype`` probabilities and saving only ``probs`` (2 B/score)."""

    @staticmethod
    def forward(
        ctx,
        scores: torch.Tensor,
        allowed: torch.Tensor | None,
        causal: bool,
        scale: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        # scores: [B, kv_heads, group, q_len, kv_len], fp32 contiguous
        batch, kv_heads, group, q_len, kv_len = scores.shape
        heads = kv_heads * group
        n_rows = batch * heads * q_len
        scores_c = scores.contiguous()
        probs = torch.empty(scores_c.shape, dtype=out_dtype, device=scores.device)

        has_mask = (not causal) and (allowed is not None)
        if has_mask:
            mask_u8 = allowed.to(torch.uint8)
            if mask_u8.ndim == 5:
                if mask_u8.shape[1] == 1 and mask_u8.shape[2] == 1:
                    mask_4d = mask_u8.view(batch, 1, q_len, kv_len).contiguous()
                    mask_stride_b = mask_4d.stride(0)
                    mask_stride_h = 0
                    mask_stride_q = mask_4d.stride(2)
                else:
                    mask_4d = mask_u8.reshape(batch, heads, q_len, kv_len).contiguous()
                    mask_stride_b = mask_4d.stride(0)
                    mask_stride_h = mask_4d.stride(1)
                    mask_stride_q = mask_4d.stride(2)
            else:
                mask_4d = mask_u8.contiguous()
                mask_stride_b = 0
                mask_stride_h = 0
                mask_stride_q = mask_4d.stride(0)
        else:
            mask_4d = probs  # unused dummy pointer
            mask_stride_b = 0
            mask_stride_h = 0
            mask_stride_q = 0

        block_n = _choose_block_n(kv_len)
        row_has_any = torch.empty((n_rows,), dtype=torch.uint8, device=scores.device)
        _fused_masked_softmax_fwd_kernel[(n_rows,)](
            scores_c,
            probs,
            mask_4d,
            row_has_any,
            n_rows,
            q_len,
            kv_len,
            heads,
            float(scale),
            mask_stride_b,
            mask_stride_h,
            mask_stride_q,
            IS_CAUSAL=causal,
            HAS_MASK=has_mask,
            BLOCK_N=block_n,
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            num_warps=8 if block_n >= 1024 else 4,
        )
        ctx.save_for_backward(probs, row_has_any)
        ctx.scale = float(scale)
        ctx.scores_dtype = scores.dtype
        ctx.q_len = q_len
        ctx.causal = causal
        return probs

    @staticmethod
    def backward(ctx, grad_probs: torch.Tensor):
        probs, row_has_any = ctx.saved_tensors
        kv_len = probs.shape[-1]
        n_rows = probs.numel() // kv_len
        grad_probs_c = grad_probs.contiguous()
        # Allocate in scores_dtype (fp32) transiently; freed right after _Fp32ScoreMatmul.backward casts to bf16.
        grad_scores = torch.empty(probs.shape, dtype=ctx.scores_dtype, device=probs.device)
        block_n = _choose_block_n(kv_len)
        _fused_softmax_bwd_kernel[(n_rows,)](
            probs,
            grad_probs_c,
            grad_scores,
            row_has_any,
            n_rows,
            ctx.q_len,
            kv_len,
            ctx.scale,
            IS_CAUSAL=ctx.causal,
            BLOCK_N=block_n,
            num_warps=8 if block_n >= 1024 else 4,
        )
        return grad_scores, None, None, None, None


def _prepare_mask_strides(
    allowed: torch.Tensor | None,
    causal: bool,
    batch: int,
    heads: int,
    q_len: int,
    kv_len: int,
    dummy: torch.Tensor,
) -> tuple[bool, torch.Tensor, int, int, int]:
    has_mask = (not causal) and (allowed is not None)
    if not has_mask:
        return False, dummy, 0, 0, 0
    assert allowed is not None
    mask_u8 = allowed.to(torch.uint8)
    if mask_u8.ndim == 5:
        if mask_u8.shape[1] == 1 and mask_u8.shape[2] == 1:
            mask_4d = mask_u8.view(batch, 1, q_len, kv_len).contiguous()
            return True, mask_4d, mask_4d.stride(0), 0, mask_4d.stride(2)
        mask_4d = mask_u8.reshape(batch, heads, q_len, kv_len).contiguous()
        return True, mask_4d, mask_4d.stride(0), mask_4d.stride(1), mask_4d.stride(2)
    mask_4d = mask_u8.contiguous()
    return True, mask_4d, 0, 0, mask_4d.stride(0)


class _FusedFp32ScoreMaskedSoftmax(torch.autograd.Function):
    """Fused fp32-logit score matmul + scaled masked softmax + bf16/fp16 cast.

    Writes ``grad_scores`` directly in ``q.dtype`` (bf16/fp16) in backward, halving transient
    backward memory and eliminating the fp32->bf16 cast pass ahead of the dQ/dK matmuls.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k_t: torch.Tensor,
        allowed: torch.Tensor | None,
        batch: int,
        kv_heads: int,
        group: int,
        q_len: int,
        kv_len: int,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        out_dtype = q.dtype
        scores = bmm_fp32(q, k_t).view(batch, kv_heads, group, q_len, kv_len)
        heads = kv_heads * group
        n_rows = batch * heads * q_len
        probs = torch.empty(scores.shape, dtype=out_dtype, device=q.device)
        has_mask, mask_4d, mask_stride_b, mask_stride_h, mask_stride_q = _prepare_mask_strides(
            allowed, causal, batch, heads, q_len, kv_len, probs
        )
        block_n = _choose_block_n(kv_len)
        row_has_any = torch.empty((n_rows,), dtype=torch.uint8, device=q.device)
        _fused_masked_softmax_fwd_kernel[(n_rows,)](
            scores,
            probs,
            mask_4d,
            row_has_any,
            n_rows,
            q_len,
            kv_len,
            heads,
            float(scale),
            mask_stride_b,
            mask_stride_h,
            mask_stride_q,
            IS_CAUSAL=causal,
            HAS_MASK=has_mask,
            BLOCK_N=block_n,
            OUT_IS_BF16=(out_dtype == torch.bfloat16),
            num_warps=8 if block_n >= 1024 else 4,
        )
        del scores
        ctx.save_for_backward(q, k_t, probs, row_has_any)
        ctx.scale = float(scale)
        ctx.q_len = q_len
        ctx.causal = causal
        ctx.bmm_shape = (batch * kv_heads, group * q_len, kv_len)
        return probs

    @staticmethod
    def backward(ctx, grad_probs: torch.Tensor):
        q, k_t, probs, row_has_any = ctx.saved_tensors
        kv_len = probs.shape[-1]
        n_rows = probs.numel() // kv_len
        grad_probs_c = grad_probs.contiguous()
        grad_scores = torch.empty(probs.shape, dtype=q.dtype, device=probs.device)
        block_n = _choose_block_n(kv_len)
        _fused_softmax_bwd_kernel[(n_rows,)](
            probs,
            grad_probs_c,
            grad_scores,
            row_has_any,
            n_rows,
            ctx.q_len,
            kv_len,
            ctx.scale,
            IS_CAUSAL=ctx.causal,
            BLOCK_N=block_n,
            num_warps=8 if block_n >= 1024 else 4,
        )
        grad_2d = grad_scores.view(*ctx.bmm_shape)
        grad_q = torch.bmm(grad_2d, k_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_k_t = torch.bmm(q.transpose(1, 2), grad_2d) if ctx.needs_input_grad[1] else None
        return grad_q, grad_k_t, None, None, None, None, None, None, None, None


def fused_fp32_score_masked_softmax(
    q: torch.Tensor,
    k_t: torch.Tensor,
    allowed: torch.Tensor | None,
    *,
    batch: int,
    kv_heads: int,
    group: int,
    q_len: int,
    kv_len: int,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    return _FusedFp32ScoreMaskedSoftmax.apply(
        q, k_t, allowed, batch, kv_heads, group, q_len, kv_len, causal, scale
    )


def fused_masked_softmax_cast(
    scores: torch.Tensor,
    allowed: torch.Tensor | None,
    *,
    causal: bool,
    scale: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _FusedMaskedSoftmaxCast.apply(scores, allowed, causal, scale, out_dtype)
