"""Differentiable attention sink for a FlashAttention output and its log-normalizer."""

import torch
import triton
import triton.language as tl

from halo.kernels.bf16 import round_bf16


@triton.jit
def _sink_grad(OUT, DY, G, DZ, DX, DLSE, DS, D: tl.constexpr, HAS_Z: tl.constexpr):
    row = tl.program_id(0)
    lane = row * D + tl.arange(0, D)
    y = tl.load(OUT + lane).to(tl.float32)
    dy = tl.load(DY + lane).to(tl.float32)
    g = tl.load(G + row)
    dz = tl.load(DZ + row) if HAS_Z else 0.0
    dot = tl.sum(y * dy, 0)
    delta = dot * g * (1.0 - g)
    if DX.dtype.element_ty == tl.bfloat16:
        tl.store(DX + lane, round_bf16(dy * g))
    else:
        tl.store(DX + lane, dy * g)
    tl.store(DLSE + row, dz * g + delta)
    tl.store(DS + row, dz * (1.0 - g) - delta)


class SinkGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, lse, sink, head_dim):
        z = lse.movedim(head_dim, -1)
        bias = sink.float().reshape(-1)
        gate = torch.sigmoid(z - bias).contiguous()
        ctx.save_for_backward(out, gate)
        ctx.head_dim, ctx.bias_shape, ctx.bias_dtype = head_dim, sink.shape, sink.dtype
        ctx.set_materialize_grads(False)
        return (out * gate.unsqueeze(-1)).to(out.dtype), torch.logaddexp(z, bias).movedim(-1, head_dim)

    @staticmethod
    def backward(ctx, dy, dz):
        out, gate = ctx.saved_tensors
        dy = torch.zeros_like(out) if dy is None else dy.contiguous()
        dx = torch.empty_like(out)
        dlse, ds = torch.empty_like(gate), torch.empty_like(gate)
        if dz is not None:
            dz = dz.movedim(ctx.head_dim, -1).contiguous()
        _sink_grad[(gate.numel(),)](out, dy, gate, dz, dx, dlse, ds, out.size(-1), dz is not None)
        bias_grad = ds.reshape(-1, ds.size(-1)).sum(0).view(ctx.bias_shape).to(ctx.bias_dtype)
        return dx, dlse.movedim(-1, ctx.head_dim).contiguous(), bias_grad, None
