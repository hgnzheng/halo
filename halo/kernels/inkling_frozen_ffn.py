"""Input-only derivative of two frozen expert projections and their gated activation."""

import logging
from functools import lru_cache

import torch

from halo.kernels import inkling_fast_packed_gemm as packed
from halo.kernels.fused_glu import _glu_backward, _glu_forward
from halo.kernels.inkling_triton_kernels_v5 import swiglu_backward, swiglu_forward
from halo.kernels.moe_permute import weighted_unpermute_backward


@lru_cache(None)
def _report_backward():
    logging.getLogger(__name__).info("Inkling frozen grouped FFN backward active")


class FrozenFFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ends, first, second, combine, fused):
        pre = packed.project(x, first, ends)
        if fused:
            h = swiglu_forward(pre, combine.gate_cap, combine.up_cap)
        else:
            gate, up = pre.chunk(2, dim=-1)
            h = _glu_forward(gate, up, combine)
        ctx.combine, ctx.fused = combine, fused
        ctx.save_for_backward(
            pre, ends, first.codes, first.scales, first.factor, second.codes, second.scales, second.factor
        )
        return packed.project(h, second, ends)

    @staticmethod
    def backward(ctx, dy):
        _report_backward()
        pre, ends, c1, s1, f1, c2, s2, f2 = ctx.saved_tensors
        dh = packed.project(dy, packed.PackedBank(c2, s2, f2), ends, dx=True)
        if ctx.fused:
            dz = swiglu_backward(pre, dh, ctx.combine.gate_cap, ctx.combine.up_cap)
        else:
            gate, up = pre.chunk(2, dim=-1)
            dz = torch.empty_like(pre)
            dg, du = dz.chunk(2, dim=-1)
            _glu_backward(gate, up, dh, dg, du, ctx.combine)
        dx = packed.project(dz, packed.PackedBank(c1, s1, f1), ends, dx=True)
        return dx, None, None, None, None, None


class RoutedDown(torch.autograd.Function):
    """Project packed gate/up rows and combine the eight local experts of each token."""

    @staticmethod
    def forward(ctx, pre, ends, bank, combine, weights, token_idx, inv_map, wave5_swiglu):
        weights, token_idx = weights.contiguous(), token_idx.contiguous()
        raw = pre.new_empty((len(pre), bank.shape[1]))
        out = packed.project(
            pre, bank, ends, route=(weights, token_idx, inv_map.contiguous(), raw, combine.gate_cap, combine.up_cap)
        )
        ctx.save_for_backward(
            pre,
            ends,
            bank.codes,
            bank.scales,
            bank.factor,
            weights,
            token_idx,
            raw if ctx.needs_input_grad[4] else None,
        )
        ctx.combine, ctx.wave5_swiglu = combine, wave5_swiglu
        return out

    @staticmethod
    def backward(ctx, grad):
        pre, ends, codes, scales, factor, weights, token_idx, raw = ctx.saved_tensors
        dy, dw = weighted_unpermute_backward(grad, raw, weights, token_idx, raw is not None)
        dz = None
        if ctx.needs_input_grad[0]:
            dh = packed.project(dy, packed.PackedBank(codes, scales, factor), ends, dx=True)
            if ctx.wave5_swiglu:
                dz = swiglu_backward(pre, dh, ctx.combine.gate_cap, ctx.combine.up_cap)
            else:
                gate, up = pre.chunk(2, dim=-1)
                dz = torch.empty_like(pre)
                dg, du = dz.chunk(2, dim=-1)
                _glu_backward(gate, up, dh, dg, du, ctx.combine)
        return dz, None, None, None, dw, None, None, None
