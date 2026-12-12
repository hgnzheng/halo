"""Packed GLU and grouped expert projections with optional output recomputation.

Backward regenerates the GLU activation from the saved packed gate and up projection.
Large batches can recompute the down projection for the router weight gradient.
"""

from __future__ import annotations

import threading
import weakref

import torch

from halo.env import env_flag, env_str
from halo.kernels.fused_glu import GluCombine, _as_rows, _glu_backward, _glu_forward
from halo.kernels.grouped_mm import grouped_mm_grads, grouped_product
from halo.kernels.moe_permute import _BLOCK_H, _weighted_unpermute_bwd_kernel, gather_reduce_rows

# The receive count follows routing skew. 160M BF16 elements occupy 305.18 MiB.
_DEFAULT_RECOMPUTE_EXPERT_OUT_ELEMS = 160_000_000


def fused_moe_tail_enabled() -> bool:
    return env_flag("HALO_OPT_FUSED_MOE_TAIL", True)


def moe_recompute_expert_out_elems(input_tokens: int | None = None) -> int:
    raw = env_str("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS")
    if raw is None or not raw.strip():
        # Only the short Gemma path opts into the larger retention budget.
        if input_tokens is not None and input_tokens <= 5120:
            return 192_000_000
        return _DEFAULT_RECOMPUTE_EXPERT_OUT_ELEMS
    return int(raw)


# Extra retained BF16 outputs share a 2 GiB budget per process (one rank).
# An autograd node owns each lease for at least the lifetime of its saved tensors.
class _ExpertOutputLease:
    def __init__(self, size):
        self.size = size


_live_expert_outputs = weakref.WeakSet()
_expert_budget_lock = threading.Lock()
_SHORT_EXTRA_BYTES = 2 * 1024**3


def expert_output_admission(elements: int, element_size: int, input_tokens: int | None):
    threshold = moe_recompute_expert_out_elems(input_tokens)
    if elements >= threshold:
        return True, None
    if input_tokens is None or elements < _DEFAULT_RECOMPUTE_EXPERT_OUT_ELEMS:
        return False, None
    if env_str("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", "").strip():
        return False, None
    size = elements * element_size
    with _expert_budget_lock:
        if sum(item.size for item in _live_expert_outputs) + size > _SHORT_EXTRA_BYTES:
            return True, None
        lease = _ExpertOutputLease(size)
        _live_expert_outputs.add(lease)
    return False, lease


class _FusedPackedGluDown(torch.autograd.Function):
    """Fused ``GluCombine.packed(gate_up) @ down_proj`` without saving the ``[N, M]`` activation."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, down_proj: torch.Tensor, offs: torch.Tensor, combine: GluCombine):
        offs_i32 = offs.to(torch.int32)
        rows2d = _as_rows(gate_up)
        width = rows2d.shape[-1] // 2
        if rows2d.shape[0] == 0:
            out = torch.empty((0, down_proj.shape[-1]), device=rows2d.device, dtype=down_proj.dtype)
        else:
            act = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
            out = grouped_product(act, down_proj, offs=offs_i32)
        ctx.save_for_backward(rows2d, down_proj, offs_i32)
        ctx.combine = combine
        ctx.gate_up_shape = gate_up.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, down_proj, offs_i32 = ctx.saved_tensors
        needs_gu, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        n_rows = rows2d.shape[0]
        width = rows2d.shape[-1] // 2
        if n_rows == 0:
            grad_gu = torch.zeros(ctx.gate_up_shape, device=rows2d.device, dtype=rows2d.dtype) if needs_gu else None
            grad_w = torch.zeros_like(down_proj) if needs_w else None
            return grad_gu, grad_w, None, None
        act = _glu_forward(rows2d[:, :width], rows2d[:, width:], ctx.combine) if needs_w else None
        grad_act, grad_w = grouped_mm_grads(act, down_proj, grad_out, offs_i32, needs_gu, needs_w)
        del act
        grad_gu = None
        if needs_gu:
            grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
            _glu_backward(
                rows2d[:, :width], rows2d[:, width:], grad_act, grad[:, :width], grad[:, width:], ctx.combine
            )
            grad_gu = grad.view(ctx.gate_up_shape)
        return grad_gu, grad_w, None, None


class _FusedPackedGluDownUnpermute(torch.autograd.Function):
    """Fused ``MoEWeightedUnpermute(GluCombine.packed(gate_up) @ down_proj, weights, ...)``.

    Drops both the ``[N, M]`` GLU activation and the ``[N, H]`` expert output from saved state,
    regenerating them locally in backward via the exact same Triton and ``F.grouped_mm`` kernels.
    """

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        down_proj: torch.Tensor,
        weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
        combine: GluCombine,
    ):
        offs_i32 = offs.to(torch.int32)
        rows2d = _as_rows(gate_up)
        weights_c = weights.contiguous()
        token_idx_c = sorted_token_idx.contiguous()
        width = rows2d.shape[-1] // 2
        if rows2d.shape[0] == 0:
            expert_out = torch.empty((0, down_proj.shape[-1]), device=rows2d.device, dtype=down_proj.dtype)
        else:
            act = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
            expert_out = grouped_product(act, down_proj, offs=offs_i32).contiguous()
            del act
        out = gather_reduce_rows(expert_out, inv_map, weights_c)
        del expert_out
        ctx.weight_grad = ctx.needs_input_grad[2]
        ctx.combine = combine
        ctx.gate_up_shape = gate_up.shape
        ctx.save_for_backward(rows2d, down_proj, weights_c, token_idx_c, offs_i32)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows2d, down_proj, weights, sorted_token_idx, offs_i32 = ctx.saved_tensors
        needs_gu, needs_w, needs_rw = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.weight_grad
        n_sorted = sorted_token_idx.shape[0]
        width = rows2d.shape[-1] // 2
        hidden = grad_out.shape[-1]

        if n_sorted == 0:
            grad_gu = torch.zeros(ctx.gate_up_shape, device=rows2d.device, dtype=rows2d.dtype) if needs_gu else None
            grad_w = torch.zeros_like(down_proj) if needs_w else None
            grad_rw = torch.zeros_like(weights) if needs_rw else None
            return grad_gu, grad_w, grad_rw, None, None, None, None

        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()

        act = _glu_forward(rows2d[:, :width], rows2d[:, width:], ctx.combine)
        expert_out = grouped_product(act, down_proj, offs=offs_i32).contiguous() if needs_rw else None

        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if needs_rw else 0, device=grad_out.device, dtype=torch.float32)
        _weighted_unpermute_bwd_kernel[(n_sorted,)](
            grad_out,
            expert_out if needs_rw else grad_expert,
            weights,
            sorted_token_idx,
            grad_expert,
            grad_weights,
            hidden,
            grad_out.stride(0),
            int(needs_rw),
            BLOCK_H=_BLOCK_H,
        )
        del expert_out

        grad_act, grad_w = grouped_mm_grads(act, down_proj, grad_expert, offs_i32, needs_gu, needs_w)
        del act, grad_expert

        grad_gu = None
        if needs_gu:
            grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
            _glu_backward(
                rows2d[:, :width], rows2d[:, width:], grad_act, grad[:, :width], grad[:, width:], ctx.combine
            )
            grad_gu = grad.view(ctx.gate_up_shape)
        del grad_act

        return (
            grad_gu,
            grad_w,
            grad_weights.to(weights.dtype) if needs_rw else None,
            None,
            None,
            None,
            None,
        )


def fused_packed_glu_down(
    gate_up: torch.Tensor, down_proj: torch.Tensor, offs: torch.Tensor, combine: GluCombine
) -> torch.Tensor:
    return _FusedPackedGluDown.apply(gate_up, down_proj, offs, combine)


def fused_packed_glu_down_unpermute(
    gate_up: torch.Tensor,
    down_proj: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
    combine: GluCombine,
) -> torch.Tensor:
    return _FusedPackedGluDownUnpermute.apply(
        gate_up, down_proj, weights, sorted_token_idx, inv_map, offs, combine
    )
