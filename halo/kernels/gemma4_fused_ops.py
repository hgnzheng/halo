"""Fused Triton decoder kernels for Gemma 4: bit-exact RoPE (``HALO_OPT_GEMMA4_ROPE``) and algebraically
equivalent top-K softmax router (``HALO_OPT_GEMMA4_ROUTER``) on Hopper and Blackwell GPUs."""

from __future__ import annotations

from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag
from halo.kernels.gemma4_attention_policy import ATTENTION_MODE, flash_sliding_enabled, sliding_plan
from halo.kernels.gemma4_perf import nvtx_range


@cache
def gemma4_rope_enabled() -> bool:
    return env_flag("HALO_OPT_GEMMA4_ROPE", True)


@cache
def gemma4_router_enabled() -> bool:
    return env_flag("HALO_OPT_GEMMA4_ROUTER", True)


@triton.jit(do_not_specialize=["seq_len", "n_heads", "x_stride_b", "x_stride_s", "x_stride_h",
                              "cos_stride_b", "cos_stride_s", "sin_stride_b", "sin_stride_s"])
def _gemma4_rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    seq_len,
    n_heads,
    x_stride_b,
    x_stride_s,
    x_stride_h,
    x_stride_d,
    cos_stride_b,
    cos_stride_s,
    cos_stride_d,
    sin_stride_b,
    sin_stride_s,
    sin_stride_d,
    HALF_D: tl.constexpr,
    BACKWARD: tl.constexpr,
    OUT_BSHD: tl.constexpr,
):
    # Each program processes one (b, s, h) head vector of length 2 * HALF_D.
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = tl.program_id(2).to(tl.int64)

    offs = tl.arange(0, HALF_D).to(tl.int64)
    x_base = x_ptr + b * x_stride_b + s * x_stride_s + h * x_stride_h
    cs_base = cos_ptr + b * cos_stride_b + s * cos_stride_s
    sn_base = sin_ptr + b * sin_stride_b + s * sin_stride_s
    if not BACKWARD and not OUT_BSHD:
        # Write directly in [B, H, S, D] contiguous layout so Gemma4TextAttention's
        # immediate `.transpose(1, 2)` becomes a zero-copy contiguous tensor for matmul/FlexAttention.
        o_base = out_ptr + ((b * n_heads + h) * seq_len + s) * (2 * HALF_D)
    else:
        # Contiguous [B, S, H, D]: zero-copy for FlashAttention-2 sliding layers (forward) and q_norm/k_norm (backward).
        o_base = out_ptr + ((b * seq_len + s) * n_heads + h) * (2 * HALF_D)

    x1_raw = tl.load(x_base + offs * x_stride_d)
    x2_raw = tl.load(x_base + (HALF_D + offs) * x_stride_d)
    c1_raw = tl.load(cs_base + offs * cos_stride_d)
    c2_raw = tl.load(cs_base + (HALF_D + offs) * cos_stride_d)
    s1_raw = tl.load(sn_base + offs * sin_stride_d)
    s2_raw = tl.load(sn_base + (HALF_D + offs) * sin_stride_d)

    if not BACKWARD:
        # Match eager `(x * cos) + (rotate_half(x) * sin)` bit-for-bit on SM80+: explicit
        # `add.rn.bf16` / `add.rn.f16` prevents ptxas from contracting mul+add into fma.rn.bf16.
        p1 = x1_raw * c1_raw
        q1 = (-x2_raw) * s1_raw
        p2 = x2_raw * c2_raw
        q2 = x1_raw * s2_raw
        if x1_raw.dtype == tl.bfloat16:
            y1 = tl.inline_asm_elementwise(
                "add.rn.bf16 $0, $1, $2;", "=h,h,h", args=[p1, q1], dtype=tl.bfloat16, is_pure=True, pack=1
            )
            y2 = tl.inline_asm_elementwise(
                "add.rn.bf16 $0, $1, $2;", "=h,h,h", args=[p2, q2], dtype=tl.bfloat16, is_pure=True, pack=1
            )
        else:
            y1 = tl.inline_asm_elementwise(
                "add.rn.f16 $0, $1, $2;", "=h,h,h", args=[p1, q1], dtype=tl.float16, is_pure=True, pack=1
            )
            y2 = tl.inline_asm_elementwise(
                "add.rn.f16 $0, $1, $2;", "=h,h,h", args=[p2, q2], dtype=tl.float16, is_pure=True, pack=1
            )
    else:
        # Exact transpose matching eager backward bit-for-bit:
        # dx1 = (dy1 * c1) + (dy2 * s2), dx2 = (dy2 * c2) + (-(dy1 * s1))
        p1 = x1_raw * c1_raw
        q1 = x2_raw * s2_raw
        p2 = x2_raw * c2_raw
        q2 = -(x1_raw * s1_raw)
        if x1_raw.dtype == tl.bfloat16:
            y1 = tl.inline_asm_elementwise(
                "add.rn.bf16 $0, $1, $2;", "=h,h,h", args=[p1, q1], dtype=tl.bfloat16, is_pure=True, pack=1
            )
            y2 = tl.inline_asm_elementwise(
                "add.rn.bf16 $0, $1, $2;", "=h,h,h", args=[p2, q2], dtype=tl.bfloat16, is_pure=True, pack=1
            )
        else:
            y1 = tl.inline_asm_elementwise(
                "add.rn.f16 $0, $1, $2;", "=h,h,h", args=[p1, q1], dtype=tl.float16, is_pure=True, pack=1
            )
            y2 = tl.inline_asm_elementwise(
                "add.rn.f16 $0, $1, $2;", "=h,h,h", args=[p2, q2], dtype=tl.float16, is_pure=True, pack=1
            )

    tl.store(o_base + offs, y1)
    tl.store(o_base + HALF_D + offs, y2)


class _Gemma4FusedRoPE(torch.autograd.Function):
    """Exact fused single-tensor RoPE for ``x: [B, S, H, D]``, ``cos/sin: [B, S, D]`` (``unsqueeze_dim=2``)."""

    @staticmethod
    @nvtx_range("gemma4/rope/forward")
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out_bshd: bool) -> torch.Tensor:
        b, s, h, d = x.shape
        half_d = d // 2
        out = torch.empty((b, s, h, d) if out_bshd else (b, h, s, d), dtype=x.dtype, device=x.device)
        _gemma4_rope_kernel[(s, h, b)](
            x,
            cos,
            sin,
            out,
            s,
            h,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            x.stride(3),
            cos.stride(0) if cos.shape[0] > 1 else 0,
            cos.stride(1), cos.stride(2),
            sin.stride(0) if sin.shape[0] > 1 else 0,
            sin.stride(1), sin.stride(2),
            HALF_D=half_d,
            BACKWARD=False,
            OUT_BSHD=out_bshd,
            num_warps=2 if half_d <= 128 else 4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(cos, sin)
        return out if out_bshd else out.transpose(1, 2)

    @staticmethod
    @nvtx_range("gemma4/rope/backward")
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        grad_out = grad_out.resolve_neg()
        b, s, h, d = grad_out.shape
        half_d = d // 2
        grad_x = torch.empty((b, s, h, d), dtype=grad_out.dtype, device=grad_out.device)
        _gemma4_rope_kernel[(s, h, b)](
            grad_out,
            cos,
            sin,
            grad_x,
            s,
            h,
            grad_out.stride(0),
            grad_out.stride(1),
            grad_out.stride(2),
            grad_out.stride(3),
            cos.stride(0) if cos.shape[0] > 1 else 0,
            cos.stride(1), cos.stride(2),
            sin.stride(0) if sin.shape[0] > 1 else 0,
            sin.stride(1), sin.stride(2),
            HALF_D=half_d,
            BACKWARD=True,
            OUT_BSHD=True,
            num_warps=2 if half_d <= 128 else 4,
            enable_fp_fusion=False,
        )
        return grad_x, None, None, None


def gemma4_fused_apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1
) -> torch.Tensor:
    """Drop-in replacement for ``modeling_gemma4.apply_rotary_pos_emb`` using Triton on CUDA ``unsqueeze_dim=2``."""
    if (
        gemma4_rope_enabled()
        and unsqueeze_dim == 2
        and x.is_cuda
        and x.ndim == 4
        and x.layout == cos.layout == sin.layout == torch.strided
        and cos.ndim == 3
        and sin.ndim == 3
        and cos.shape == sin.shape
        and cos.device == x.device == sin.device
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1:] == (x.shape[1], x.shape[-1])
        and 0 < x.shape[0] <= 65535 and 0 < x.shape[2] <= 65535
        and x.shape[1] > 0
        and 32 <= x.shape[-1] <= 512
        and not (x.is_neg() or cos.is_neg() or sin.is_neg())
        and (x.shape[-1] & (x.shape[-1] - 1)) == 0
        and x.dtype in (torch.bfloat16, torch.float16)
        and cos.dtype == x.dtype
        and sin.dtype == x.dtype
        and not cos.requires_grad
        and not sin.requires_grad
    ):
        plan = sliding_plan.get()
        if plan is None or ATTENTION_MODE == 0:
            layout = x.shape[-1] <= 256 and x.shape[0] * x.shape[1] >= 2048 and flash_sliding_enabled()
        else:
            layout = plan.use_flash or plan.global_varlen
        return _Gemma4FusedRoPE.apply(x, cos, sin, layout)
    cos_u = cos.unsqueeze(unsqueeze_dim)
    sin_u = sin.unsqueeze(unsqueeze_dim)
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return (x * cos_u) + (torch.cat((-x2, x1), dim=-1) * sin_u)


@triton.jit
def _selected_scale_kernel(weights, indices, scale, out, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    active = i < size
    idx = tl.load(indices + i, mask=active, other=0)
    weight = tl.load(weights + i, mask=active, other=0)
    factor = tl.load(scale + idx, mask=active, other=0).to(tl.float32)
    tl.store(out + i, weight * factor, mask=active)


class _SelectedExpertScale(torch.autograd.Function):
    """Fuse only the gather and multiply after HF normalizes its selected probabilities."""

    @staticmethod
    @nvtx_range("gemma4/router_scale/forward")
    def forward(ctx, weights, indices, scale):
        ctx.save_for_backward(weights, indices, scale)
        out = torch.empty_like(weights)
        _selected_scale_kernel[(triton.cdiv(out.numel(), 256),)](weights, indices, scale, out, out.numel(), BLOCK=256)
        return out

    @staticmethod
    @nvtx_range("gemma4/router_scale/backward")
    def backward(ctx, grad_out):
        weights, indices, scale = ctx.saved_tensors
        grad_weights = grad_out * scale[indices] if ctx.needs_input_grad[0] else None
        grad_scale = None
        if ctx.needs_input_grad[2]:
            grad_scale = torch.zeros_like(scale)
            grad_scale.index_put_((indices,), (grad_out * weights).to(scale.dtype), accumulate=True)
        return grad_weights, None, grad_scale


def _bf16_router(router, hidden_states):
    hidden = router.norm(hidden_states) * router.scale * router.scalar_root_size
    probabilities = F.softmax(router.proj(hidden), dim=-1, dtype=torch.float32)
    weights, indices = torch.topk(probabilities, k=router.config.top_k_experts, dim=-1)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    return probabilities, _SelectedExpertScale.apply(weights, indices, router.per_expert_scale), indices


@triton.jit(do_not_specialize=["n_rows"])
def _topk_softmax_scale_bwd_kernel(
    q_ptr,
    idx_ptr,
    scale_ptr,
    gout_ptr,
    dz_ptr,
    dscale_ptr,
    n_rows,
    grad_row_stride,
    grad_col_stride,
    E: tl.constexpr,
    K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= n_rows:
        return
    ks = tl.arange(0, K)
    idx = tl.load(idx_ptr + row * K + ks).to(tl.int64)
    q = tl.load(q_ptr + row * K + ks).to(tl.float32)
    g = tl.load(gout_ptr + row * grad_row_stride + ks * grad_col_stride).to(tl.float32)
    sc = tl.load(scale_ptr + idx).to(tl.float32)
    u = g * sc
    dot = tl.sum(q * u, axis=0)
    dz = q * (u - dot)
    tl.store(dz_ptr + row * E + idx, dz)
    tl.atomic_add(dscale_ptr + idx, g * q)


class _FusedTopKSoftmaxScale(torch.autograd.Function):
    """Algebraically equivalent top-K softmax + per-expert scale without full-E softmax backward."""

    @staticmethod
    @nvtx_range("gemma4/router_topk/forward")
    def forward(ctx, logits: torch.Tensor, per_expert_scale: torch.Tensor, top_k: int):
        top_vals, top_idx = torch.topk(logits.float(), k=top_k, dim=-1)
        q = F.softmax(top_vals, dim=-1)
        out = q * per_expert_scale[top_idx]
        ctx.save_for_backward(q, top_idx, per_expert_scale)
        ctx.num_experts = logits.shape[-1]
        ctx.logits_dtype = logits.dtype
        return out, top_idx

    @staticmethod
    @nvtx_range("gemma4/router_topk/backward")
    def backward(ctx, grad_out: torch.Tensor, _grad_idx):
        q, top_idx, per_expert_scale = ctx.saved_tensors
        n_rows, k = q.shape
        e = ctx.num_experts
        dz = torch.zeros((n_rows, e), device=q.device, dtype=ctx.logits_dtype)
        dscale = torch.zeros((e,), device=q.device, dtype=torch.float32)
        _topk_softmax_scale_bwd_kernel[(n_rows,)](
            q.contiguous(),
            top_idx.contiguous(),
            per_expert_scale.contiguous(),
            grad_out,
            dz,
            dscale,
            n_rows,
            grad_out.stride(0),
            grad_out.stride(1),
            E=e,
            K=k,
            num_warps=1,
        )
        return dz, dscale.to(per_expert_scale.dtype), None
