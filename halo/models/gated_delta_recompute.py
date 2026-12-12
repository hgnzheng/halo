"""Gated DeltaNet recompute handoff, paired Q/K L2 norm, and Qwen3.5 zero-centered RMSNorm."""

from __future__ import annotations

import importlib
import logging
from contextvars import ContextVar
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from liger_kernel.ops import LigerRMSNormFunction
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.gdn_chunk import (
    GdnQkv,
    gdn_gate_grad,
    supports_gdn_gate_grad,
    supports_gdn_qkv,
    warm_gdn_chunk,
)
from halo.kernels.gdn_conv import ConvQkv, chunk_norm, chunk_norm_backward, supports_conv_qkv
from halo.kernels.gdn_cuda_graph import gdn_cuda_graph_enabled, gdn_cuda_graphs, supports_gdn_cuda_graph
from halo.kernels.quack_qwen35 import quack_rmsnorm
from halo.models.gradient_checkpointing import (
    active_recompute_scope,
    in_backward_pass,
    patch_layer_forward,
)

logger = logging.getLogger(__name__)

_HANDOFF_PATCHED_ATTR = "_halo_gdn_handoff_patched"
_FUSED_GATE_PATCHED_ATTR = "_halo_gdn_fused_gate_patched"
_NATIVE_RMS_PATCHED_ATTR = "_halo_qwen35_native_rmsnorm_patched"
_NORM_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_graph_recompute = ContextVar("gdn_graph_recompute", default=False)


def gdn_recompute_handoff_enabled() -> bool:
    return env_flag("HALO_OPT_GDN_RECOMPUTE_HANDOFF", True)


def gdn_fused_gate_enabled() -> bool:
    return env_flag("HALO_OPT_GDN_FUSED_GATE", True)


def qwen35_native_rmsnorm_enabled() -> bool:
    return env_flag("HALO_OPT_QWEN35_NATIVE_RMSNORM", True)


def _is_fla_chunk_gdn(fn: Any, fla_chunk_fn: Any) -> bool:
    """Resolve Halo's device-aware hub dispatcher wrapper cleanly back to FLA's ``chunk_gated_delta_rule``."""
    return fn is fla_chunk_fn or getattr(fn, "_halo_resolved_impl", None) is fla_chunk_fn


def _in_checkpoint_recompute() -> bool:
    scope = active_recompute_scope()
    if scope is not None:
        return bool(scope.is_recompute)
    return bool(in_backward_pass())


@triton.jit
def _l2norm_tile(x, y, rstd, rows, width: tl.constexpr, bd: tl.constexpr, bt: tl.constexpr):
    row = tl.program_id(0) * bt + tl.arange(0, bt)
    col = tl.arange(0, bd)
    offset = row[:, None].to(tl.int64) * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    values = tl.load(x + offset, valid, other=0).to(tl.float32)
    inv_norm = 1.0 / tl.sqrt(tl.sum(values * values, 1) + 1e-6)
    tl.store(y + offset, values * inv_norm[:, None], valid)
    tl.store(rstd + row, inv_norm, row < rows)


@triton.jit(do_not_specialize=["q_rows", "k_rows"])
def _paired_l2norm_fwd_kernel(
    q,
    k,
    q_out,
    k_out,
    q_rstd,
    k_rstd,
    q_rows,
    k_rows,
    q_width: tl.constexpr,
    k_width: tl.constexpr,
    q_bd: tl.constexpr,
    k_bd: tl.constexpr,
    bt: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _l2norm_tile(q, q_out, q_rstd, q_rows, q_width, q_bd, bt)
    else:
        _l2norm_tile(k, k_out, k_rstd, k_rows, k_width, k_bd, bt)


@triton.jit
def _l2norm_bwd_tile(y, rstd, dy, dx, rows, width: tl.constexpr, bd: tl.constexpr, bt: tl.constexpr):
    row = tl.program_id(0) * bt + tl.arange(0, bt)
    col = tl.arange(0, bd)
    offset = row[:, None].to(tl.int64) * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    values = tl.load(y + offset, valid, other=0).to(tl.float32)
    grad = tl.load(dy + offset, valid, other=0).to(tl.float32)
    inv_norm = tl.load(rstd + row, row < rows, other=0)
    dot = tl.sum(values * grad, 1)
    tl.store(dx + offset, grad * inv_norm[:, None] - dot[:, None] * values * inv_norm[:, None], valid)


@triton.jit(do_not_specialize=["q_rows", "k_rows"])
def _paired_l2norm_bwd_kernel(
    q,
    k,
    q_rstd,
    k_rstd,
    dq,
    dk,
    dq_out,
    dk_out,
    q_rows,
    k_rows,
    q_width: tl.constexpr,
    k_width: tl.constexpr,
    q_bd: tl.constexpr,
    k_bd: tl.constexpr,
    bt: tl.constexpr,
):
    if tl.program_id(1) == 0:
        _l2norm_bwd_tile(q, q_rstd, dq, dq_out, q_rows, q_width, q_bd, bt)
    else:
        _l2norm_bwd_tile(k, k_rstd, dk, dk_out, k_rows, k_width, k_bd, bt)


def _paired_l2norm_launch(q: torch.Tensor, k: torch.Tensor):
    q_width, k_width = q.shape[-1], k.shape[-1]
    q_rows, k_rows = q.numel() // q_width, k.numel() // k_width
    bt = 16 if max(q_width, k_width) <= 512 else 1
    return (triton.cdiv(max(q_rows, k_rows), bt), 2), (
        q_rows,
        k_rows,
        q_width,
        k_width,
        triton.next_power_of_2(q_width),
        triton.next_power_of_2(k_width),
        bt,
    )


def _paired_l2norm_fwd(q: torch.Tensor, k: torch.Tensor):
    q, k = q.contiguous(), k.contiguous()
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    q_rstd = torch.empty(q.shape[:-1], dtype=torch.float32, device=q.device)
    k_rstd = torch.empty(k.shape[:-1], dtype=torch.float32, device=k.device)
    grid, launch = _paired_l2norm_launch(q, k)
    if grid[0]:
        _paired_l2norm_fwd_kernel[grid](q, k, q_out, k_out, q_rstd, k_rstd, *launch)
    return q_out, q_rstd, k_out, k_rstd


def _paired_l2norm_bwd(q, q_rstd, k, k_rstd, dq, dk):
    dq_out, dk_out = torch.empty_like(q), torch.empty_like(k)
    grid, launch = _paired_l2norm_launch(q, k)
    if grid[0]:
        _paired_l2norm_bwd_kernel[grid](
            q, k, q_rstd, k_rstd, dq.contiguous(), dk.contiguous(), dq_out, dk_out, *launch
        )
    return dq_out, dk_out


def _warm_paired_l2norm(model: torch.nn.Module) -> None:
    if not (gdn_recompute_handoff_enabled() and env_flag("HALO_OPT_GDN_PAIRED_L2NORM", True)):
        return
    layouts = set()
    for module in model.modules():
        width = getattr(module, "head_k_dim", None)
        if width is not None:
            parameter = next(module.parameters(), None)
            if parameter is not None and parameter.is_cuda:
                layouts.add((width, parameter.device))
    for width, device in sorted(layouts, key=str):
        with torch.cuda.device(device):
            for dtype in _NORM_DTYPES:
                q = torch.ones((1, 8, 2, width), device=device, dtype=dtype)
                k = torch.ones((1, 8, 1, width), device=device, dtype=dtype)
                q_out, q_rstd, k_out, k_rstd = _paired_l2norm_fwd(q, k)
                _paired_l2norm_bwd(q_out, q_rstd, k_out, k_rstd, q, k)


def _chunk_gated_delta_rule_fwd_with_handoff(
    gdc: Any,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    use_gate_in_kernel: bool,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
    norm_inputs=None,
):
    g_input = g if use_gate_in_kernel else None
    if use_gate_in_kernel:
        g = gdc.gdn_gate_chunk_cumsum(
            g=g,
            A_log=A_log,
            chunk_size=chunk_size,
            scale=gdc.RCP_LN2,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    else:
        g = gdc.chunk_local_cumsum(
            g,
            chunk_size=chunk_size,
            scale=gdc.RCP_LN2,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
    w, u, A = gdc.chunk_gated_delta_rule_fwd_intra(
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    h, v_new, final_state = gdc.chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
        chunk_size=chunk_size,
    )
    if norm_inputs is not None:
        o = chunk_norm(q, k, v_new, h, g, *norm_inputs, scale)
    else:
        o = gdc.chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            state_v_first=state_v_first,
            chunk_size=chunk_size,
        )
    return g, o, A, final_state, initial_state, g_input, [w, h, v_new]


def _chunk_gated_delta_rule_bwd_from_handoff(
    gdc: Any,
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    handoff: list[torch.Tensor],
    scale: float,
    initial_state: torch.Tensor | None,
    do: torch.Tensor,
    dht: torch.Tensor | None,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_indices: torch.LongTensor | None,
    use_gate_in_kernel: bool,
    g_input: torch.Tensor | None,
    A_log: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    chunk_size: int,
):
    w, h, v_new = handoff
    dv = gdc.chunk_bwd_dv_local(
        q=q,
        k=k,
        g=g,
        do=do,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
    )
    dh, dh0, dv = gdc.chunk_gated_delta_rule_bwd_dhu(
        q=q,
        k=k,
        w=w,
        g=g,
        h0=initial_state,
        dht=dht,
        do=do,
        dv=dv,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
        chunk_size=chunk_size,
    )
    dq, dk, dw, dg = gdc.chunk_bwd_dqkwg(
        q=q,
        k=k,
        v=v_new,
        w=w,
        g=g,
        h=h,
        dv=dv,
        do=do,
        dh=dh,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        state_v_first=state_v_first,
        chunk_size=chunk_size,
    )
    # Drop ALL references to the single-layer handoff tensors immediately before WY backward.
    handoff.clear()
    del w, h, v_new
    dk2, dv, db, dg2 = gdc.prepare_wy_repr_bwd(
        k=k,
        v=v,
        beta=beta,
        g=g,
        A=A,
        dw=dw,
        du=dv,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dk.add_(dk2)
    if (
        use_gate_in_kernel and cu_seqlens is None and chunk_indices is None and chunk_size == 64
        and supports_gdn_gate_grad(dg, dg2, g_input, A_log, dt_bias)
    ):
        dg, dA_log, ddt_bias = gdn_gate_grad(dg, dg2, g_input, A_log, dt_bias)
        return dq, dk, dv, db, dg, dh0, dA_log, ddt_bias
    dg.add_(dg2)
    dg = gdc.chunk_local_cumsum(
        dg,
        chunk_size=chunk_size,
        reverse=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    dA_log, ddt_bias = None, None
    if use_gate_in_kernel:
        dg, dA_log, ddt_bias = gdc.gdn_gate_bwd(g=g_input, A_log=A_log, dt_bias=dt_bias, dyg=dg)
    return dq, dk, dv, db, dg, dh0, dA_log, ddt_bias


def _static_gdn_forward(gdc, scale, chunk_size, q, k, v, g, beta, A_log, dt_bias):
    g, o, A, _, _, _, handoff = _chunk_gated_delta_rule_fwd_with_handoff(
        gdc,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=scale,
        initial_state=None,
        output_final_state=False,
        state_v_first=False,
        cu_seqlens=None,
        chunk_indices=None,
        use_gate_in_kernel=True,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )
    return o.to(q.dtype), g, A, handoff


def _static_gdn_backward(gdc, scale, chunk_size, inputs, state, do):
    q, k, v, g_input, beta, A_log, dt_bias = inputs
    _, g, A, handoff = state
    return _chunk_gated_delta_rule_bwd_from_handoff(
        gdc,
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A=A,
        handoff=list(handoff),
        scale=scale,
        initial_state=None,
        do=do,
        dht=None,
        state_v_first=False,
        cu_seqlens=None,
        chunk_indices=None,
        use_gate_in_kernel=True,
        g_input=g_input,
        A_log=A_log,
        dt_bias=dt_bias,
        chunk_size=chunk_size,
    )


class _GatedChunk(torch.autograd.Function):
    """Use FLA's intra-chunk solve, recurrent scan and adjoint for the rectangular training graph."""

    @staticmethod
    def forward(ctx, gdc, q, k, v, a, beta, log, bias, z, weight, eps):
        ctx.gdc, ctx.eps = gdc, eps
        g, outputs, A, _, _, _, state = _chunk_gated_delta_rule_fwd_with_handoff(
            gdc, q=q, k=k, v=v, g=a, beta=beta, scale=128**-0.5, initial_state=None,
            output_final_state=False, state_v_first=False, cu_seqlens=None, chunk_indices=None,
            use_gate_in_kernel=True, A_log=log, dt_bias=bias, chunk_size=64, norm_inputs=(z, weight, eps),
        )
        out, raw, inv = outputs
        ctx.save_for_backward(q, k, v, a, beta, log, bias, z, weight, g, A, raw, inv, *state)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        q, k, v, a, beta, log, bias, z, weight, g, A, raw, inv, *state = ctx.saved_tensors
        do, dz, dw = chunk_norm_backward(grad, raw, z, weight, inv, ctx.eps)
        grads = _static_gdn_backward(
            ctx.gdc, 128**-0.5, 64, (q, k, v, a, beta, log, bias), (raw, g, A, state), do
        )
        dq, dk, dv, db, da, _, dlog, dbias = grads
        return None, dq.to(q), dk.to(k), dv.to(v), da.to(a), db.to(beta), dlog, dbias, dz, dw, None


def _prepare_gdn_original(gdc, inputs):
    # Keep FLA's ordinary Q/K normalization here and the paired norm in recompute.
    q, k, v, g, beta, A_log, dt_bias = inputs
    q, _ = gdc.l2norm_fwd(q.contiguous())
    k, _ = gdc.l2norm_fwd(k.contiguous())
    return q, k, v, g, beta, A_log, dt_bias


def _replay_gdn_forward(gdc, inputs, scale, chunk_size, *, recompute, prepare=None):
    # Hopper's Torch fallback uses data-dependent boolean indexing.
    if not env_flag("HALO_TRITON_GATED_BWD", True):
        return None
    mode = (
        scale,
        chunk_size,
        env_flag("HALO_TRITON_GATED_BWD_BF16", True),
        env_flag("HALO_OPT_GDN_GRAPH_PREP", True),
        env_flag("HALO_OPT_HF_GDN_FUSION"),
        env_flag("HALO_OPT_HF_GDN_TILED"),
        env_flag("HALO_OPT_GDN_DIRECT_WRITE", True),
        env_flag("HALO_OPT_GDN_FUSED_BACKWARD_2K"),
        env_flag("HALO_OPT_GDN_FUSED_BACKWARD", True),
    )
    return gdn_cuda_graphs.replay_forward(
        inputs,
        mode,
        partial(_static_gdn_forward, gdc, scale, chunk_size),
        partial(_static_gdn_backward, gdc, scale, chunk_size),
        recompute=recompute,
        prepare=prepare,
    )


def patch_gdn_recompute_handoff() -> bool:
    """Install single-layer recompute-to-backward state handoff on ``ChunkGatedDeltaRuleFunction`` (idempotent)."""
    gdc = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    fn_cls = gdc.ChunkGatedDeltaRuleFunction
    if getattr(fn_cls, _HANDOFF_PATCHED_ATTR, False):
        return True

    orig_fwd = fn_cls.forward
    orig_bwd = fn_cls.backward
    guarded_orig_fwd = gdc.input_guard(gdc.autocast_custom_fwd(orig_fwd))
    guarded_orig_bwd = gdc.input_guard(gdc.autocast_custom_bwd(orig_bwd))

    @gdc.input_guard
    @gdc.autocast_custom_fwd
    def _handoff_fwd_impl(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        initial_state: torch.Tensor,
        output_final_state: bool,
        state_v_first: bool = False,
        cu_seqlens: torch.LongTensor | None = None,
        cu_seqlens_cpu: torch.LongTensor | None = None,
        chunk_indices: torch.LongTensor | None = None,
        use_qk_l2norm_in_kernel: bool = False,
        use_gate_in_kernel: bool = False,
        A_log: torch.Tensor | None = None,
        dt_bias: torch.Tensor | None = None,
        use_beta_sigmoid_in_kernel: bool = False,
        allow_neg_eigval: bool = False,
        cp_context=None,
        chunk_size: int = 64,
    ):
        q_rstd, k_rstd = None, None
        paired_l2norm = use_qk_l2norm_in_kernel and q.is_cuda and env_flag("HALO_OPT_GDN_PAIRED_L2NORM", True)
        if paired_l2norm:
            q, q_rstd, k, k_rstd = _paired_l2norm_fwd(q, k)
        elif use_qk_l2norm_in_kernel:
            q, q_rstd = gdc.l2norm_fwd(q)
            k, k_rstd = gdc.l2norm_fwd(k)

        beta_raw = beta
        if use_beta_sigmoid_in_kernel:
            beta = gdc.fused_beta_sigmoid(beta_raw, scale=2.0 if allow_neg_eigval else 1.0)

        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = gdc.prepare_chunk_indices(cu_seqlens, chunk_size, cu_seqlens_cpu=cu_seqlens_cpu)

        replay = None
        if (
            _graph_recompute.get()
            and use_gate_in_kernel
            and A_log is not None
            and dt_bias is not None
            and not state_v_first
            and chunk_size == 64
            and supports_gdn_cuda_graph(
                q,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                initial_state=initial_state,
                output_final_state=output_final_state,
                cp_context=cp_context,
            )
        ):
            replay = _replay_gdn_forward(gdc, (q, k, v, g, beta, A_log, dt_bias), scale, chunk_size, recompute=True)
        if replay is None:
            g, o, A, final_state, initial_state, g_input, handoff = _chunk_gated_delta_rule_fwd_with_handoff(
                gdc,
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                scale=scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_gate_in_kernel=use_gate_in_kernel,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=chunk_size,
            )
        else:
            o, ctx._halo_gdn_graph_lease = replay
            ctx._halo_gdn_graph_recompute = True
            g_input = g
            g = A = final_state = handoff = None
        ctx.save_for_backward(
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
            g_input,
            A_log,
            dt_bias,
            *(handoff or ()),
        )
        # Expose the recurrent intermediates to the decoder graph's saved tensor hooks.
        ctx._halo_recompute_handoff = handoff is not None
        ctx.scale = scale
        ctx.chunk_size = chunk_size
        ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        ctx.paired_l2norm = paired_l2norm
        ctx.use_beta_sigmoid_in_kernel = use_beta_sigmoid_in_kernel
        ctx.allow_neg_eigval = allow_neg_eigval
        ctx.cp_context = cp_context
        ctx.state_v_first = state_v_first
        ctx.use_gate_in_kernel = use_gate_in_kernel
        return o.to(q.dtype), final_state

    @staticmethod
    def forward_with_handoff(
        ctx,
        q,
        k,
        v,
        g,
        beta,
        scale,
        initial_state,
        output_final_state,
        state_v_first=False,
        cu_seqlens=None,
        cu_seqlens_cpu=None,
        chunk_indices=None,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        A_log=None,
        dt_bias=None,
        use_beta_sigmoid_in_kernel=False,
        allow_neg_eigval=False,
        cp_context=None,
        chunk_size=64,
    ):
        wants_handoff = (
            gdn_recompute_handoff_enabled()
            and cp_context is None
            and not output_final_state
            and any(ctx.needs_input_grad[:5])
            and _in_checkpoint_recompute()
        )
        if wants_handoff:
            forward = _handoff_fwd_impl
        else:
            forward = orig_fwd if env_flag("HALO_OPT_GDN_HANDOFF_DISPATCH", True) else guarded_orig_fwd
        return forward(
            ctx,
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            state_v_first,
            cu_seqlens,
            cu_seqlens_cpu,
            chunk_indices,
            use_qk_l2norm_in_kernel,
            use_gate_in_kernel,
            A_log,
            dt_bias,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            cp_context,
            chunk_size,
        )

    @gdc.input_guard
    @gdc.autocast_custom_bwd
    def _handoff_bwd_impl(ctx, do: torch.Tensor, dht: torch.Tensor):

        (
            q,
            q_rstd,
            k,
            k_rstd,
            v,
            g,
            beta_raw,
            beta,
            A,
            initial_state,
            cu_seqlens,
            chunk_indices,
            g_input,
            A_log,
            dt_bias,
            *handoff,
        ) = ctx.saved_tensors
        grads = None
        if getattr(ctx, "_halo_gdn_graph_recompute", False):
            lease = ctx._halo_gdn_graph_lease
            ctx._halo_gdn_graph_lease = None
            if lease is not None:
                grads = gdn_cuda_graphs.replay_backward(lease, do)
            if grads is None:
                # The graph may be unavailable when backward is itself captured.
                _, g, A, handoff = _static_gdn_forward(
                    gdc, ctx.scale, ctx.chunk_size, q, k, v, g_input, beta, A_log, dt_bias
                )
        if grads is None:
            grads = _chunk_gated_delta_rule_bwd_from_handoff(
                gdc,
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                A=A,
                handoff=handoff,
                scale=ctx.scale,
                initial_state=initial_state,
                do=do,
                dht=dht,
                state_v_first=ctx.state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_indices=chunk_indices,
                use_gate_in_kernel=ctx.use_gate_in_kernel,
                g_input=g_input,
                A_log=A_log,
                dt_bias=dt_bias,
                chunk_size=ctx.chunk_size,
            )
        dq, dk, dv, db, dg, dh0, dA_log, ddt_bias = grads
        del handoff
        if ctx.paired_l2norm:
            dq, dk = _paired_l2norm_bwd(q, q_rstd, k, k_rstd, dq, dk)
        elif ctx.use_qk_l2norm_in_kernel:
            dq = gdc.l2norm_bwd(q, q_rstd, dq)
            dk = gdc.l2norm_bwd(k, k_rstd, dk)
        if ctx.use_beta_sigmoid_in_kernel:
            db = gdc.fused_beta_sigmoid_bwd(beta_raw, db, scale=2.0 if ctx.allow_neg_eigval else 1.0)
        dg_ref = g_input if (ctx.use_gate_in_kernel and g_input is not None) else g
        return (
            dq.to(q),
            dk.to(k),
            dv.to(v),
            dg.to(dg_ref),
            db.to(beta_raw),
            None,
            dh0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            dA_log,
            ddt_bias,
            None,
            None,
            None,
            None,
        )

    @staticmethod
    def backward_with_handoff(ctx, do: torch.Tensor, dht: torch.Tensor):
        if getattr(ctx, "_halo_recompute_handoff", False) or getattr(
            ctx, "_halo_gdn_graph_recompute", False
        ):
            return _handoff_bwd_impl(ctx, do, dht)
        backward = orig_bwd if env_flag("HALO_OPT_GDN_HANDOFF_DISPATCH", True) else guarded_orig_bwd
        return backward(ctx, do, dht)

    patch_layer_forward(fn_cls, forward_with_handoff)
    fn_cls.backward = backward_with_handoff
    setattr(fn_cls, _HANDOFF_PATCHED_ATTR, True)
    logger.debug("Installed recompute-aware single-layer GDN state handoff")
    return True


def patch_qwen35_gdn_fused_gate() -> bool:
    """Route ``Qwen3_5MoeGatedDeltaNet.forward`` training calls directly through FLA's fused gate kernel."""
    modeling = importlib.import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    gdc = importlib.import_module("fla.ops.gated_delta_rule.chunk")
    cls = getattr(modeling, "Qwen3_5MoeGatedDeltaNet", None)
    if cls is None or getattr(cls, _FUSED_GATE_PATCHED_ATTR, False):
        return cls is not None

    orig_forward = cls.forward
    fla_chunk_fn = gdc.chunk_gated_delta_rule
    prepare_original = partial(_prepare_gdn_original, gdc)

    def gdn_fused_gate_forward(
        self,
        hidden_states: torch.Tensor,
        cache=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        cu_seqlens_peek = kwargs.get("cu_seq_lens_q")
        if not (
            gdn_fused_gate_enabled()
            and cache is None
            and hidden_states.is_cuda
            and hidden_states.shape[1] > 1
            and (cu_seqlens_peek is None or hidden_states.shape[0] == 1)
            and _is_fla_chunk_gdn(modeling.torch_chunk_gated_delta_rule, fla_chunk_fn)
            and self.A_log.ndim == 1
            and self.dt_bias.ndim == 1
        ):
            return orig_forward(self, hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        hidden_states = modeling.apply_mask_to_padding_states(hidden_states, attention_mask)
        return gdn_body(self, hidden_states, kwargs, core_graph=True)

    def gdn_body(self, hidden_states, kwargs, *, core_graph):
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        projected = mixed_qkv.transpose(1, 2)
        packed = supports_conv_qkv(projected, b, self, kwargs)
        if packed:
            query, key, value, beta_arg = ConvQkv.apply(projected, self.conv1d.weight.squeeze(1), b)
            normalized = True
        else:
            mixed_qkv = modeling.causal_conv1d_fn(
                mixed_qkv,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
                **kwargs,
            )
            mixed_qkv = mixed_qkv.transpose(1, 2)
            packed = supports_conv_qkv(mixed_qkv, b, self, kwargs, packed=True)
            normalized = packed or supports_gdn_qkv(mixed_qkv, self)
            if packed:
                query, key, value, beta_arg = ConvQkv.apply(mixed_qkv, None, b)
            elif normalized:
                beta_arg = b.sigmoid()
                query, key, value = GdnQkv.apply(mixed_qkv)
            else:
                beta_arg = b.sigmoid()
                query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
                query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
                key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
                value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        cu_seqlens = kwargs.pop("cu_seq_lens_q", None)
        cu_seqlens_cpu = kwargs.pop("cu_seqlens_cpu", None)
        chunk_indices = kwargs.pop("chunk_indices", None)
        cp_context = kwargs.pop("cp_context", None)
        scale = self.head_k_dim**-0.5

        if (
            packed and not core_graph and env_flag("HALO_OPT_HF_CHUNK_NORM")
            and seq_len % 64 == 0 and batch_size * seq_len < 2**17
            and getattr(type(self.norm), "_halo_liger_patched_role", None) == "gated_rms_norm"
            and self.norm.activation in ("swish", "silu") and self.norm.weight.shape == (128,)
            and self.norm.weight.dtype in (torch.bfloat16, torch.float32)
            and z.dtype == torch.bfloat16 and z.shape == value.shape
            and all(x.is_contiguous() for x in (z, a, self.A_log, self.dt_bias, self.norm.weight))
        ):
            result = _GatedChunk.apply(
                gdc, query, key, value, a, beta_arg, self.A_log, self.dt_bias, z, self.norm.weight, self.norm.eps
            )
            return self.out_proj(result.view(batch_size, seq_len, -1))

        core_attn_out = None
        graph_slot = None
        if (
            core_graph
            and not getattr(self, "_halo_price_eager_activations", False)
            and gdn_cuda_graph_enabled()
            and gdn_recompute_handoff_enabled()
            and (scope := active_recompute_scope()) is not None
            and scope.grad_enabled
        ):
            graph_slot = scope.slot(self, "gdn_cuda_graph")
        if (
            graph_slot is not None
            and not scope.is_recompute
            and not torch.is_grad_enabled()
            and supports_gdn_cuda_graph(
                query,
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
                chunk_indices=chunk_indices,
                initial_state=None,
                output_final_state=False,
                cp_context=cp_context,
            )
        ):
            replay = _replay_gdn_forward(
                gdc,
                (query, key, value, a, beta_arg, self.A_log, self.dt_bias),
                scale,
                64,
                recompute=False,
                prepare=None if normalized else prepare_original,
            )
            if replay is not None:
                core_attn_out, _ = replay
                graph_slot["replayed"] = True

        if core_attn_out is None:
            # Only a reentrant original forward ran under no_grad and set the slot.
            token = _graph_recompute.set(True) if graph_slot and graph_slot.get("replayed") else None
            try:
                core_attn_out, _ = gdc.ChunkGatedDeltaRuleFunction.apply(
                    query,
                    key,
                    value,
                    a,
                    beta_arg,
                    scale,
                    None,
                    False,
                    False,
                    cu_seqlens,
                    cu_seqlens_cpu,
                    chunk_indices,
                    not normalized,
                    True,
                    self.A_log,
                    self.dt_bias,
                    False,  # beta_arg already contains sigmoid(b)
                    False,
                    cp_context,
                    64,
                )
            finally:
                if token is not None:
                    _graph_recompute.reset(token)
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    def rectangular_body():
        if (
            gdn_fused_gate_enabled()
            and gdn_recompute_handoff_enabled()
            and env_flag("HALO_TRITON_GATED_BWD", True)
            and _is_fla_chunk_gdn(modeling.torch_chunk_gated_delta_rule, fla_chunk_fn)
            and getattr(gdc.ChunkGatedDeltaRuleFunction, _HANDOFF_PATCHED_ATTR, False)
        ):
            return gdn_body
        return None

    gdn_fused_gate_forward._halo_rectangular_body = rectangular_body
    patch_layer_forward(cls, gdn_fused_gate_forward)
    setattr(cls, _FUSED_GATE_PATCHED_ATTR, True)
    logger.debug("Installed Qwen3.5 GDN fused gate forward")
    return True


def qwen35_native_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Exact zero-centered Gemma-mode RMSNorm ``_norm(x.float()) * (1.0 + w.float())`` via C++ ``F.rms_norm``.

    Always promotes both activation and weight to FP32 before adding ``1.0`` so BF16 weights never suffer
    offset-rounding drift against eager ``Qwen3_5MoeRMSNorm``.
    """
    shape = (hidden_states.shape[-1],)
    eps = getattr(self, "variance_epsilon", None)
    if eps is None:
        eps = self.eps
    return F.rms_norm(hidden_states.float(), shape, self.weight.float() + 1.0, eps).type_as(hidden_states)


@triton.jit(do_not_specialize=["rows", "eps"])
def _qwen35_rmsnorm_fwd_kernel(
    x, w, y, r, rows, eps, width: tl.constexpr, bd: tl.constexpr, bm: tl.constexpr,
    other=None, residual_out=None, residual_join: tl.constexpr = False,
):
    row = tl.program_id(0) * bm + tl.arange(0, bm)
    col = tl.arange(0, bd)
    offset = row[:, None].to(tl.int64) * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    values = tl.load(x + offset, valid, other=0).to(tl.float32)
    if residual_join:
        delta = tl.load(other + offset, valid, other=0).to(tl.float32)
        rounded = (values + delta).to(tl.bfloat16)
        tl.store(residual_out + offset, rounded, valid)
        values = rounded.to(tl.float32)
    weight = tl.load(w + col, col < width, other=0).to(tl.float32) + 1.0
    inv_rms = tl.rsqrt(tl.sum(values * values, 1) / width + eps)
    tl.store(y + offset, (values * inv_rms[:, None]) * weight[None, :], valid)
    if r is not None:
        tl.store(r + row, inv_rms, row < rows)


@triton.jit(do_not_specialize=["rows"])
def _qwen35_rmsnorm_bwd_dx_kernel(
    x,
    w,
    r,
    dy,
    dx,
    dw_partial,
    rows,
    width: tl.constexpr,
    bd: tl.constexpr,
    bm: tl.constexpr,
    residual_grad=None,
):
    pid = tl.program_id(0)
    col = tl.arange(0, bd)
    weight = tl.load(w + col, col < width, other=0).to(tl.float32) + 1.0
    dw = tl.full((bm, bd), 0, tl.float32)
    for start in range(pid * bm, rows, tl.num_programs(0) * bm):
        row = start + tl.arange(0, bm)
        offset = row[:, None].to(tl.int64) * width + col[None, :]
        valid = (row[:, None] < rows) & (col[None, :] < width)
        values = tl.load(x + offset, valid, other=0).to(tl.float32)
        grad = tl.load(dy + offset, valid, other=0).to(tl.float32)
        inv_rms = tl.load(r + row, row < rows, other=0)
        u = grad * weight[None, :]
        mean = tl.sum(u * values, 1) / width
        correction = (values * inv_rms[:, None]) * (inv_rms * mean)[:, None]
        norm_grad = inv_rms[:, None] * (u - correction)
        if residual_grad is not None:
            # Match the BF16 gradient through the cast before adding the residual branch.
            direct = tl.load(residual_grad + offset, valid, other=0).to(tl.float32)
            norm_grad = norm_grad.to(tl.bfloat16).to(tl.float32) + direct
        tl.store(dx + offset, norm_grad, valid)
        dw += grad * (values * inv_rms[:, None])
    tl.store(dw_partial + pid * width + col, tl.sum(dw, 0), col < width)


class _Qwen35ZeroCenteredRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps, other=None):
        # Save the inputs themselves so autograd still checks their versions for strided views.
        width = x.shape[-1]
        rows = x.numel() // width
        bm = 16 if width <= 512 else 4 if width <= 4096 else 1
        grid = (triton.cdiv(rows, bm),)
        x_contig = x.contiguous()
        w_contig = w.contiguous()
        y = torch.empty_like(x_contig)
        r = torch.empty((rows,), dtype=torch.float32, device=x.device)
        residual = torch.empty_like(x_contig) if other is not None else None
        _qwen35_rmsnorm_fwd_kernel[grid](
            x_contig,
            w_contig,
            y,
            r,
            rows,
            eps,
            width,
            triton.next_power_of_2(width),
            bm,
            other=other,
            residual_out=residual,
            residual_join=other is not None,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x if residual is None else residual, w, r)
        ctx.bm = bm
        return y if residual is None else (residual, y)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        dy = grad_outputs[-1]
        x, w, r = ctx.saved_tensors
        width = x.shape[-1]
        rows = r.numel()
        blocks = min(triton.cdiv(rows, ctx.bm), 256)
        x_contig = x.contiguous()
        dx = torch.empty_like(x_contig)
        residual_grad = grad_outputs[0].contiguous() if len(grad_outputs) == 2 else None
        dw_partial = torch.empty((blocks, width), dtype=torch.float32, device=x.device)
        _qwen35_rmsnorm_bwd_dx_kernel[(blocks,)](
            x_contig,
            w.contiguous(),
            r,
            dy.contiguous(),
            dx,
            dw_partial,
            rows,
            width,
            triton.next_power_of_2(width),
            ctx.bm,
            residual_grad=residual_grad,
            # Keep the row grouping for dW while distributing its FP32 partials.
            num_warps=8 if ctx.bm * triton.next_power_of_2(width) >= 8192 else 4,
            num_stages=1,
            enable_fp_fusion=False,
        )
        dw = dw_partial.sum(0).to(w.dtype)
        if residual_grad is not None:
            return dx, dw, None, dx
        return dx, dw, None


def qwen35_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    weight = self.weight
    if hidden_states.is_cuda and env_flag("HALO_OPT_HF_QUACK_RMS"):
        eps = getattr(self, "variance_epsilon", None)
        return quack_rmsnorm(hidden_states, weight, self.eps if eps is None else eps)
    if hidden_states.is_cuda and not env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True):
        # Match LigerRMSNormForQwen3Next, including FP32 weight offset and a non-mutating backward.
        eps = getattr(self, "variance_epsilon", None)
        return LigerRMSNormFunction.apply(
            hidden_states, weight, self.eps if eps is None else eps, 1.0, "gemma", False, None
        )
    if not (
        hidden_states.is_cuda
        and hidden_states.numel()
        and weight.ndim == 1
        and weight.numel() == hidden_states.shape[-1]
        # Small residual planes do not amortize the separate Triton launch.
        and not (weight.numel() == 2048 and hidden_states.nbytes <= 4 << 20)
        and weight.device == hidden_states.device
        and hidden_states.dtype in _NORM_DTYPES
        and weight.dtype in _NORM_DTYPES
        and type(hidden_states) in (torch.Tensor, torch.nn.Parameter)
        and type(weight) in (torch.Tensor, torch.nn.Parameter)
    ):
        return qwen35_native_rmsnorm_forward(self, hidden_states)
    eps = getattr(self, "variance_epsilon", None)
    return _Qwen35ZeroCenteredRMSNormFn.apply(hidden_states, weight, self.eps if eps is None else eps)


def can_join_qwen35_residual(a, b, weight):
    return (
        a.is_cuda and not env_flag("HALO_OPT_HF_QUACK_RMS")
        and a.ndim == 3 and a.shape == b.shape and a.shape[-1] == 2048
        and 0 < a.nbytes <= 8 << 20
        and a.dtype == b.dtype == torch.bfloat16
        and weight.shape == (2048,) and weight.dtype in _NORM_DTYPES
        and a.device == b.device == weight.device
        and all(
            type(x) in (torch.Tensor, torch.nn.Parameter) and x.is_contiguous() and not x.is_neg()
            for x in (a, b, weight)
        )
        and env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True)
        and not torch.are_deterministic_algorithms_enabled()
    )


def qwen35_residual_norm(a, b, weight, eps):
    """Original checkpoint pass only. Preserve the BF16 rounding of the residual before RMS."""
    width = a.shape[-1]
    rows = a.numel() // width
    if (
        not env_flag("HALO_OPT_HF_QUACK_RMS")
        and width == 2048 and a.nbytes > 4 << 20 and a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
        and weight.shape == (width,) and weight.dtype in _NORM_DTYPES
        and a.is_contiguous() and b.is_contiguous() and weight.is_contiguous()
        and env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True)
    ):
        residual = torch.empty_like(a)
        y = torch.empty_like(a)
        _qwen35_rmsnorm_fwd_kernel[(triton.cdiv(rows, 4),)](
            a, weight, y, None, rows, eps, width, width, 4,
            other=b, residual_out=residual, residual_join=True, enable_fp_fusion=False,
        )
        return residual, y
    residual = a + b
    return residual, qwen35_rmsnorm_forward(SimpleNamespace(weight=weight, variance_epsilon=eps), residual)


def _warm_qwen35_rmsnorm(model: torch.nn.Module) -> None:
    quack = env_flag("HALO_OPT_HF_QUACK_RMS")
    reference = not quack and not env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True)
    layouts = set()
    for module in model.modules():
        if getattr(type(module), _NATIVE_RMS_PATCHED_ATTR, False):
            weight = module.weight
            if weight.is_cuda and type(weight) in (torch.Tensor, torch.nn.Parameter) and weight.dtype in _NORM_DTYPES:
                layouts.add((weight.numel(), weight.device, weight.dtype))
    for width, device, loaded_dtype in sorted(layouts, key=str):
        with torch.cuda.device(device):
            for input_dtype in _NORM_DTYPES:
                for weight_dtype in {loaded_dtype, input_dtype, torch.float32}:
                    x = torch.ones((32, width), device=device, dtype=input_dtype, requires_grad=True)
                    w = torch.zeros((width,), device=device, dtype=weight_dtype, requires_grad=True)
                    if reference:
                        y = LigerRMSNormFunction.apply(x, w, 1e-6, 1.0, "gemma", False, None)
                        torch.autograd.grad(y, (x, w), torch.ones_like(y))
                        continue
                    if quack:
                        quack_rmsnorm(x.detach(), w.detach(), 1e-6)
                        y = quack_rmsnorm(x, w, 1e-6)
                        torch.autograd.grad(y, (x, w), torch.ones_like(y))
                        continue
                    y = _Qwen35ZeroCenteredRMSNormFn.apply(x, w, 1e-6)
                    torch.autograd.grad(y, (x, w), torch.ones_like(y))
                    if width == 2048 and input_dtype == torch.bfloat16:
                        residual, y = _Qwen35ZeroCenteredRMSNormFn.apply(x, w, 1e-6, x)
                        torch.autograd.grad((residual, y), (x, w), (torch.ones_like(x), torch.ones_like(y)))


def patch_qwen35_native_rmsnorm() -> bool:
    """Bind a Qwen3.5-MoE-scoped native C++ ``F.rms_norm`` subclass on ``modeling_qwen3_5_moe.Qwen3_5MoeRMSNorm``.

    Never mutates shared ``LigerRMSNormForQwen3Next.forward`` so other model families stay untouched.
    """
    if not qwen35_native_rmsnorm_enabled():
        return False
    modeling = importlib.import_module("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
    cls = getattr(modeling, "Qwen3_5MoeRMSNorm", None)
    if cls is None or getattr(cls, _NATIVE_RMS_PATCHED_ATTR, False):
        return cls is not None

    class _Qwen35MoeNativeRMSNorm(cls):
        forward = qwen35_rmsnorm_forward

    _Qwen35MoeNativeRMSNorm.__name__ = "Qwen3_5MoeRMSNorm"
    _Qwen35MoeNativeRMSNorm.__qualname__ = "Qwen3_5MoeRMSNorm"
    _Qwen35MoeNativeRMSNorm.__module__ = modeling.__name__
    setattr(_Qwen35MoeNativeRMSNorm, _NATIVE_RMS_PATCHED_ATTR, True)
    modeling.Qwen3_5MoeRMSNorm = _Qwen35MoeNativeRMSNorm
    logger.debug("Installed scoped zero-centered RMSNorm subclass on modeling_qwen3_5_moe.Qwen3_5MoeRMSNorm")
    return True


def warm_gated_delta_norms(model: torch.nn.Module) -> None:
    """Compile the enabled norm kernels for the model's gated DeltaNet and Qwen3.5 norm layouts."""
    with torch.inference_mode(False), torch.enable_grad():
        if env_flag("HALO_OPT_HF_GDN_FUSION"):
            devices = set()
            for module in model.modules():
                if type(module).__name__ == "Qwen3_5MoeGatedDeltaNet":
                    device = module.A_log.device
                    if device.type == "cuda" and device not in devices:
                        with torch.cuda.device(device):
                            warm_gdn_chunk(module, device)
                        devices.add(device)
        _warm_paired_l2norm(model)
        _warm_qwen35_rmsnorm(model)
