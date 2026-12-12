"""The EP1 Mini message gate. Each BF16 projection keeps its own input adjoint."""

import functools
from typing import NamedTuple

import torch
import torch.nn.functional as F

from halo.kernels import inkling_mini
from halo.kernels.inkling_dense import FrozenLinear
from halo.kernels.inkling_gate_norm import GatedRMS
from halo.kernels.inkling_norm import InklingRMS
from halo.kernels.inkling_pointwise import MessageGateMix, mix_forward, mix_vjp
from halo.kernels.inkling_w7 import GatePair, SmallRMS
from halo.models.families import inkling2_graph
from halo.models.families.inkling2_banks import gate_consumer, rms_destination


def eligible(module, h, m):
    layers = (module.down_proj, module.forget_gate_proj, module.message_gate_proj)
    return (
        h.is_cuda
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
        and not torch.is_inference_mode_enabled()
        and h.device == m.device
        and h.shape == m.shape
        and h.numel() > 0
        and h.dtype in (torch.bfloat16, torch.float32)
        and m.dtype in (torch.bfloat16, torch.float32)
        and "forward" not in vars(module.norm)
        and next(module.norm.parameters(), None) is None
        and next(module.norm.buffers(), None) is None
        and not module.norm._forward_hooks
        and not module.norm._forward_pre_hooks
        and h.shape[-1] <= 8192
        and type(module.norm).__name__ == "Inkling2LoopUnweightedRMSNorm"
        and all(
            type(layer) is torch.nn.Linear
            and "forward" not in vars(layer)
            and not layer._backward_hooks
            and not layer._backward_pre_hooks
            and type(layer.weight) is torch.nn.Parameter
            and not layer.weight.requires_grad
            and layer.bias is None
            and layer.weight.device == h.device
            and layer.weight.dtype == torch.bfloat16
            and not layer._forward_pre_hooks
            and not layer._forward_hooks
            for layer in layers
        )
    )


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, logits):
        ctx.save_for_backward(h, m, logits)
        return mix_forward(h, m, logits)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        return mix_vjp(*ctx.saved_tensors, dy)


def fused_gate(module, h, m, use_graph):
    # Keep the actual norm, two BF16 GEMMs and their individual cast edges.
    # Only the final elementwise interpolation uses a custom derivative.
    def body(h, m, down, forget, gain):
        h, m = h.float(), m.float()
        u = torch.cat((module.norm(h), module.norm(m)), dim=-1)
        z = F.linear(u.to(down.dtype), down).float()
        f = F.linear(z.to(forget.dtype), forget)
        g = F.linear(z.to(gain.dtype), gain)
        return (_Mix.apply(h, m, torch.stack((f, g))),)

    args = (h, m, module.down_proj.weight, module.forget_gate_proj.weight, module.message_gate_proj.weight)
    if use_graph and module.training and not torch.is_grad_enabled() and all(a.is_contiguous() for a in args):
        return inkling2_graph.replay_gate("forward", args, body, module.norm.eps, 1)[0]
    return body(*args)[0]


class _GateInputs(NamedTuple):
    consumer: torch.nn.Module
    hidden: torch.Tensor
    message: torch.Tensor
    low: torch.Tensor
    forget: torch.Tensor
    gain: torch.Tensor


def _can_defer_mix(module, consumer, hidden):
    # Only the two pinned loop decoder classes pass each gate result straight to one norm.
    return (
        consumer is not None
        and getattr(consumer.forward, "_inkling_w6_rms", False)
        and getattr(consumer, "_inkling_wave5_fused", False)
        and not getattr(consumer, "_inkling_use_quack", False)
        and type(consumer).__name__ == "Inkling2LoopRMSNorm"
        and getattr(consumer, "with_scale", True)
        and not consumer.weight.requires_grad
        and consumer.weight.shape == (hidden.size(-1),)
        and consumer.weight.is_contiguous()
        and not (
            module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
        )
        and not torch.nn.modules.module._global_forward_hooks
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not torch.nn.modules.module._global_backward_hooks
        and not torch.nn.modules.module._global_backward_pre_hooks
        and rms_destination(consumer, hidden) == torch.bfloat16
    )


def install_w6_rmsnorm(module):
    """Bind after Liger has selected its forward. Keep that forward outside full-loop fusion."""
    original = module.forward
    if getattr(original, "_inkling_w6_rms", False):
        return
    weighted = type(module).__name__ == "Inkling2LoopRMSNorm"

    @functools.wraps(original)
    def forward(hidden_states):
        if isinstance(hidden_states, _GateInputs):
            if hidden_states.consumer is not module:
                raise RuntimeError("Unexpected normalization after the Mini message gate")
            inkling_mini.count_dispatch(module, "gate_rms")
            return GatedRMS.apply(*hidden_states[1:], module.weight, module.variance_epsilon)
        if (
            getattr(module, "_inkling_wave5_fused", False)
            and inkling_mini.options.w6_rmsnorm
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.float32, torch.bfloat16)
            and hidden_states.numel()
            and hidden_states.shape[-1] <= 8192
        ):
            w = module.weight if weighted and getattr(module, "with_scale", True) else None
            eps = module.variance_epsilon if weighted else module.eps
            if w is None or (w.is_contiguous() and w.shape == (hidden_states.shape[-1],)):
                if inkling_mini.options.w7_rms_rows and w is None and hidden_states.shape[-1] <= 256:
                    inkling_mini.count_dispatch(module, "w7_rms_rows")
                    return SmallRMS.apply(hidden_states, eps)
                inkling_mini.count_dispatch(module, "rms_norm")

                dtype = rms_destination(module, hidden_states)
                if dtype != hidden_states.dtype:
                    inkling_mini.count_dispatch(module, "w9_rms_cast")
                if w is not None and getattr(module, "_inkling_use_quack", False):
                    from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional training backend

                    inkling_mini.count_dispatch(module, "quack_norm")
                    return rmsnorm(hidden_states, weight=w, eps=eps, out_dtype=dtype)
                return InklingRMS.apply(hidden_states, None, w, eps, dtype)
        return original(hidden_states)

    forward._inkling_w6_rms = True
    module.forward = forward


def w6_message_gate(module, hidden, message):
    # Cast once so both the residual and normalization gradients accumulate
    # in FP32 before propagating into either original (possibly BF16) input.
    h, m = hidden.float(), message.float()
    norm = module.norm
    if (
        inkling_mini.options.w6_rmsnorm
        and type(norm).__name__ == "Inkling2LoopUnweightedRMSNorm"
        and not (norm._forward_pre_hooks or norm._forward_hooks or norm._backward_hooks or norm._backward_pre_hooks)
    ):
        operand = InklingRMS.apply(h, m, None, norm.eps, module.down_proj.weight.dtype)
    else:
        operand = torch.cat((norm(h), norm(m)), dim=-1).to(module.down_proj.weight.dtype)
    if (
        getattr(module, "_inkling_use_pack", False)
        and operand.dtype == torch.bfloat16
        and operand.numel() // operand.size(-1) % 16 == 0
        and getattr(module, "_inkling_down_pack", None) is not None
        and getattr(module, "_inkling_pair_pack", None) is not None
    ):
        inkling_mini.count_dispatch(module, "message_fp8")
        z = FrozenLinear.apply(operand, module._inkling_down_pack)
        f, g = FrozenLinear.apply(z, module._inkling_pair_pack).chunk(2, -1)
        return MessageGateMix.apply(h, m, f, g)
    # Preserve module calls, adapter weights and the autocast behavior of each projection.
    z = module.down_proj(operand)
    if (
        inkling_mini.options.w7_gate_pair
        and all(
            type(layer) is torch.nn.Linear
            and "forward" not in vars(layer)
            and not (
                layer._forward_hooks or layer._forward_pre_hooks or layer._backward_hooks or layer._backward_pre_hooks
            )
            and layer.bias is None
            and not layer.weight.requires_grad
            and layer.weight.device == z.device
            and layer.weight.dtype == z.dtype
            for layer in (module.forget_gate_proj, module.message_gate_proj)
        )
        and z.dtype == torch.bfloat16
        and z.shape == (*h.shape[:-1], 64)
        and all(
            w.shape == (h.shape[-1], 64) and w.is_contiguous()
            for w in (module.forget_gate_proj.weight, module.message_gate_proj.weight)
        )
    ):
        inkling_mini.count_dispatch(module, "w7_gate_pair")
        consumer = gate_consumer(module)
        if _can_defer_mix(module, consumer, h):
            return _GateInputs(consumer, h, m, z, module.forget_gate_proj.weight, module.message_gate_proj.weight)
        return GatePair.apply(
            h, m, z, module.forget_gate_proj.weight, module.message_gate_proj.weight, torch.is_grad_enabled()
        )
    z = z.float()
    f = module.forget_gate_proj(z.to(module.forget_gate_proj.weight.dtype))
    g = module.message_gate_proj(z.to(module.message_gate_proj.weight.dtype))
    return MessageGateMix.apply(h, m, f, g)
