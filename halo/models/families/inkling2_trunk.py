"""Regional compilation inside Mini's existing reentrant checkpoint calls."""

import functools
import logging
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from halo.env import env_flag
from halo.kernels import inkling_mini
from halo.kernels.inkling_dense import FrozenLinear, PackedQKV
from halo.kernels.inkling_loop_lora import LoopLoRA
from halo.kernels.inkling_triton_kernels_v5 import LoraAB
from halo.kernels.inkling_trunk import LoraAdd

FULL_TRUNK = env_flag("HALO_OPT_INKLING_FULL_TRUNK_GRAPH", False)
# Inductor's CUDA graph tree manager owns one pool per device. It tracks
# outstanding tensors at graph breaks, including tensors saved by autograd.
_OPTIONS = {"triton.cudagraphs": True, "triton.cudagraph_trees": True, "graph_partition": True}


_qkv = ContextVar("inkling_qkv", default=None)


@contextmanager
def shared_qkv(attention, shared):
    # Only the sliding decoder without messages feeds one normalized state to
    # all three projections. The loop decoder can create three BF16 casts of it.
    pack = getattr(attention, "_inkling_qkv", None) if shared else None
    if pack is None or not all(getattr(module, "_inkling_wave5_fused", False) for module in pack[1]):
        yield
        return
    token = _qkv.set((pack, {}, {}))
    try:
        yield
    finally:
        _qkv.reset(token)


def base_projection(linear, base, x):
    active = _qkv.get()
    if active is not None:
        (_, modules, weight, widths), parts, _ = active
        if linear in modules:
            if not parts:
                inkling_mini.count_dispatch(linear, "packed_qkv")
                with torch.no_grad():
                    result = torch.nn.functional.linear(x, weight)
                    parts.update(zip(modules, result.split(widths, -1), strict=True))
            return PackedQKV.apply(x, parts[linear], base.weight)
    return base(x)


def low_projection(linear, a, x):
    """Batch the three rank-16 products only when the sliding decoder shares its input."""
    active = _qkv.get()
    if active is None or linear not in active[0][1]:
        return a(x)
    (_, modules, _, _), _, parts = active
    if not parts:
        weights = []
        for module in modules:
            if type(module) is not type(linear) or module.disable_adapters or module.merged or module.lora_variant:
                return a(x)
            names = module.active_adapters
            if len(names) != 1 or names[0] not in module.lora_A:
                return a(x)
            shrink = module.lora_A[names[0]]
            if (
                type(shrink) is not torch.nn.Linear
                or shrink.bias is not None
                or "forward" in vars(shrink)
                or shrink._forward_hooks
                or shrink._forward_pre_hooks
                or shrink._backward_hooks
                or shrink._backward_pre_hooks
                or shrink.weight.shape != (16, x.size(-1))
                or shrink.weight.dtype != x.dtype
                or shrink.weight.device != x.device
            ):
                return a(x)
            weights.append(shrink.weight)
        # Capture the stack itself so every replay reads the current optimizer values.
        with torch.no_grad():
            rows = x.reshape(-1, x.size(-1)).expand(len(weights), -1, -1)
            low = torch.bmm(rows, torch.stack(weights).transpose(1, 2))
            for module, weight, result in zip(modules, weights, low.unbind(), strict=True):
                parts[module] = weight, weight._version, result.view(*x.shape[:-1], 16)
        inkling_mini.count_dispatch(linear, "batched_qkv_lora")
    weight, version, projection = parts[linear]
    if weight is not a.weight or weight._version != version:
        return a(x)
    return PackedQKV.apply(x, projection, weight)


def compile_trunk(body):
    return torch.compile(body, dynamic=False, fullgraph=False, options=_OPTIONS)


def eager_boundary(fn):
    return torch.compiler.disable(fn) if FULL_TRUNK else fn


def residual_attention(states, query):
    """For the small block axis, reduce over values directly instead of batched 1-row GEMMs."""
    scores = states @ query.T * states.shape[-1] ** -0.5
    weights = scores.softmax(dim=-2).to(scores.dtype)
    # Match the input cast of the second autocast matmul and its fp32 accumulator.
    values = states.to(scores.dtype).float()
    return (weights.float().unsqueeze(-1) * values.unsqueeze(-2)).sum(-3).to(scores.dtype)


def install_lora_epilogue(linear):
    """Install on the reference attention projections after PEFT has attached its adapters."""
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415 - optional training backend

    if type(linear) is not LoraLinear or "forward" in vars(linear):
        return
    original = linear.forward

    @functools.wraps(original)
    def forward(x, *args, **kwargs):
        active = linear.active_adapters
        if not (
            linear.training
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not args
            and not kwargs
            and len(active) == 1
            and not linear.disable_adapters
            and not linear.merged
            and not linear.lora_variant
            and active[0] in linear.lora_A
        ):
            return original(x, *args, **kwargs)
        adapter = active[0]
        a, b = linear.lora_A[adapter], linear.lora_B[adapter]
        base, dropout = linear.base_layer, linear.lora_dropout[adapter]
        if (
            type(dropout) is not torch.nn.Identity
            or type(base) is not torch.nn.Linear
            or type(a) is not torch.nn.Linear
            or type(b) is not torch.nn.Linear
            or b.in_features != 16
            or b.bias is not None
            or any(p.weight.dtype != x.dtype for p in (a, b, base))
            or any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks for m in (dropout, b))
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != x.dtype)
        ):
            return original(x, *args, **kwargs)

        if inkling_mini.options.loop_graph:
            if (
                not inkling_mini.options.fuse_lora
                or not getattr(linear, "_inkling_wave5_fused", False)
                or a.bias is not None
                or a._forward_hooks
                or a._forward_pre_hooks
                or a._backward_hooks
                or "forward" in vars(a)
                or "forward" in vars(b)
                or not x.numel()
            ):
                return original(x, *args, **kwargs)
            # For wide outputs W6 recomputes X @ A.T for every 128-column
            # tile. Compute it once, then fuse B, scale and base addition.
            # Narrow keys and values must also consume their strided slices.
            shared = _qkv.get()
            if inkling_mini.options.w7_lora_split and (
                not inkling_mini.options.w6_close
                or b.out_features >= 1024
                or (shared is not None and linear in shared[0][1])
            ):
                inkling_mini.count_dispatch(linear, "w7_lora_split")
                pack = getattr(linear, "_inkling_base_pack", None)
                if (
                    pack is not None
                    and getattr(linear, "_inkling_use_pack", False)
                    and x.numel() // x.size(-1) % 16 == 0
                ):
                    inkling_mini.count_dispatch(linear, "dense_fp8")
                    projected = FrozenLinear.apply(x, pack)
                else:
                    projected = base_projection(linear, base, x)
                queue = getattr(linear, "_inkling_loop_grads", None)
                if queue is not None and x.numel() // x.size(-1) % 32 == 0:
                    with torch.no_grad():
                        low = low_projection(linear, a, x)
                    return LoopLoRA.apply(projected, x, low, a.weight, b.weight, linear.scaling[adapter], queue)
                return LoraAdd.apply(projected, low_projection(linear, a, x), b.weight, linear.scaling[adapter])

            return LoraAB.apply(base(x), x, a.weight, b.weight, linear.scaling[adapter])
        return LoraAdd.apply(base(x), a(x), b.weight, linear.scaling[adapter])

    linear.forward = forward


def arm_checkpointed_trunk(model):
    # The EP trainer has already installed GC on the live modules and cleared
    # TrainingArguments.gradient_checkpointing to prevent a second installation.
    decoders = [
        m
        for m in model.modules()
        if type(m).__name__
        in {
            "Inkling2LoopSlidingDecoderLayer",
            "Inkling2LoopFullDecoderLayer",
            "Inkling2LoopSlidingLoopDecoderLayer",
            "Inkling2LoopFullLoopDecoderLayer",
        }
    ]
    if not decoders or not all(m.gradient_checkpointing for m in decoders):
        return False
    for decoder in decoders:
        decoder._halo_capture_trunk = True
        decoder.self_attn.relative_position_bias._halo_capture_trunk = True
        decoder.mlp._halo_capture_trunk = True
        for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            gate = getattr(decoder, name, None)
            if gate is not None:
                gate._halo_capture_trunk = True
        for name in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            install_lora_epilogue(getattr(decoder.self_attn, name).linear)
    for residual in model.modules():
        if type(residual).__name__ == "Inkling2LoopMessageAttentionResidual":
            residual._halo_capture_trunk = True
    logging.getLogger(__name__).info(
        "Enabled regional CUDA graphs inside %d checkpointed Mini decoders", len(decoders)
    )
    return True
