"""Frozen Mini projection packs. LoRA stays in the original BF16 autograd path."""

from dataclasses import dataclass

import torch

from halo.kernels.inkling_fp8_reference import quantize_rows_cpu


@dataclass(frozen=True)
class DensePack:
    codes: torch.Tensor
    columns: torch.Tensor
    transpose: torch.Tensor
    ones: torch.Tensor
    signature: tuple


def signature(weights):
    return tuple((id(w), w.data_ptr(), w._version, w.shape, w.stride(), w.dtype, w.device) for w in weights)


def plain(layer):
    return (
        type(layer) is torch.nn.Linear
        and layer.bias is None
        and not layer.weight.requires_grad
        and layer.weight.dtype == torch.bfloat16
        and "forward" not in vars(layer)
        and not (
            layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks or layer._backward_pre_hooks
        )
    )


def quantize_dense(x):
    if x.is_cuda:
        from halo.kernels.halo_fp8_frozen_moe import (  # noqa: PLC0415 - avoid loading the GPU expert path on CPU
            quantize_rows,
        )

        return quantize_rows(x)
    return quantize_rows_cpu(x)


@torch.no_grad()
def pack_frozen(*weights):
    if not weights or any(
        w.requires_grad or w.dtype != torch.bfloat16 or w.ndim != 2 or w.size(0) % 16 or w.size(1) % 16
        for w in weights
    ):
        raise ValueError("expected aligned, frozen BF16 matrices")
    w = weights[0] if len(weights) == 1 else torch.cat(weights)
    codes, scale = quantize_dense(w)
    # dX uses the same quantization as forward. Fold column scales into dY
    # before row quantization. Both GEMMs require column-major right operands.
    return DensePack(
        codes, scale.view(1, -1), codes.T.contiguous(), scale.new_ones((1, w.size(1))), signature(weights)
    )


def _mm(x, codes, columns):
    q, rows = quantize_dense(x)
    if x.is_cuda:
        return torch._scaled_mm(q, codes.T, rows[:, None], columns, out_dtype=torch.bfloat16, use_fast_accum=False)
    return ((q.float() @ codes.float().T) * rows[:, None] * columns).bfloat16()


class FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pack):
        ctx.pack = pack
        ctx.shape = x.shape
        out = _mm(x.reshape(-1, x.shape[-1]), pack.codes, pack.columns)
        return out.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, dy):
        pack = ctx.pack
        scaled = dy.reshape(-1, dy.shape[-1]).float() * pack.columns
        return _mm(scaled, pack.transpose, pack.ones).view(ctx.shape), None


def _prepare(owner, name, *layers):
    if not all(plain(layer) and layer.weight.is_cuda for layer in layers):
        setattr(owner, name, None)
        return 0
    weights = tuple(layer.weight for layer in layers)
    previous = getattr(owner, name, None)
    if previous is None or previous.signature != signature(weights):
        setattr(owner, name, pack_frozen(*weights))
    return 1


def prepare_projections(layers):
    """Own one pack per physical projection even when the loop calls it three times."""
    count = 0
    for layer in layers:
        attn = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(attn, name).linear
            if hasattr(projection, "base_layer"):
                count += _prepare(projection, "_inkling_base_pack", projection.base_layer)
        for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            gate = getattr(layer, name, None)
            if gate is not None:
                count += _prepare(gate, "_inkling_down_pack", gate.down_proj)
                count += _prepare(gate, "_inkling_pair_pack", gate.forget_gate_proj, gate.message_gate_proj)
    return count


class PackedQKV(torch.autograd.Function):
    """Link one projection to its own BF16 input cast and, for LoRA, its trainable weight."""

    @staticmethod
    def forward(ctx, x, projection, weight):
        ctx.save_for_backward(weight, x if ctx.needs_input_grad[2] else None)
        return projection

    @staticmethod
    def backward(ctx, grad):
        weight, x = ctx.saved_tensors
        dw = None if x is None else grad.reshape(-1, weight.size(0)).T @ x.reshape(-1, weight.size(1))
        return grad @ weight if ctx.needs_input_grad[0] else None, None, dw


@torch.no_grad()
def prepare_qkv(layers, budget=None):
    count = 0
    for layer in layers:
        if getattr(layer, "attention_type", None) != "sliding_attention":
            continue
        attn = layer.self_attn
        projections = (attn.q_proj, attn.k_proj, attn.v_proj)
        modules = tuple(p.linear for p in projections)
        bases = tuple(getattr(m, "base_layer", None) for m in modules)
        if not all(plain(b) for b in bases) or any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
            for m in (attn, *projections, *modules)
        ):
            attn._inkling_qkv = None
            continue
        weights = tuple(m.weight for m in bases)
        previous = getattr(attn, "_inkling_qkv", None)
        key = signature(weights)
        if previous is None or previous[0] != key or previous[1] != modules:
            if budget is not None:
                need = sum(w.nbytes for w in weights)
                if need > budget:
                    attn._inkling_qkv = None
                    continue
                budget -= need
            attn._inkling_qkv = key, modules, torch.cat(weights), tuple(w.size(0) for w in weights)
        count += 1
    return count
