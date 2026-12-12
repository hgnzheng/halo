"""Install Mini-only candidates after PEFT and the model's norm patches."""

from functools import wraps

import torch

from halo.kernels import inkling_mini
from halo.kernels.inkling_w7 import HeadClip, OutputGate


def position_scale(positions, floor, alpha):
    """Mini uses logarithmic scaling for queries and relative logits. Share it across both and all passes."""
    version = None if positions.is_inference() else positions._version
    key = (version, floor, alpha)
    cached = getattr(positions, "_inkling_log_scale", None)
    if version is not None and cached is not None and cached[0] == key:
        return cached[1]
    scale = 1.0 + alpha * torch.log(((positions + 1).float() / floor).clamp(min=1.0))
    if version is not None:
        positions._inkling_log_scale = (key, scale)
    return scale


def _install_position_scale(module):
    """Share the scale only on this clip's child instance, leaving other layers untouched."""
    if "forward" in vars(module):
        return None

    @wraps(module.forward)
    def scale_states(hidden_states, position_ids):
        scale = position_scale(position_ids, module.log_scaling_n_floor, module.log_scaling_alpha)
        return (hidden_states.float() * scale[..., None, None]).to(hidden_states.dtype)

    module.forward = scale_states
    return scale_states


def install_clip(module):
    original = module.forward
    if getattr(original, "_w7_installed", False):
        return
    logarithmic = type(module).__name__ == "Inkling2LoopLogScaledL2Clip"
    children = tuple(module.children())
    scale_states = _install_position_scale(module.log_scale) if logarithmic else None

    @wraps(original)
    def forward(hidden_states, position_ids=None):
        x = hidden_states
        weight = getattr(module, "scale", None)
        pos = position_ids if logarithmic else None
        if (
            getattr(module, "_inkling_wave5_fused", False)
            and x.is_cuda
            and x.ndim == 4
            and 0 < x.shape[-1] <= 256
            and x.numel()
            and x.dtype in (torch.float32, torch.bfloat16)
            and (
                weight is None
                or (
                    weight.shape == x.shape[-2:]
                    and weight.is_contiguous()
                    and weight.device == x.device
                    and not weight.requires_grad
                )
            )
            and all(
                not (
                    m._forward_hooks
                    or m._forward_pre_hooks
                    or m._backward_hooks
                    or m._backward_pre_hooks
                    or ("forward" in vars(m) and m.forward is not scale_states)
                )
                for m in children
            )
            and (
                not logarithmic
                or (
                    pos is not None
                    and pos.device == x.device
                    and pos.dtype in (torch.int32, torch.int64)
                    and pos.shape in ((1, x.shape[1]), x.shape[:2])
                )
            )
        ):
            inkling_mini.count_dispatch(module, "w7_clip")
            if logarithmic:
                log = module.log_scale
                scale = position_scale(pos, log.log_scaling_n_floor, log.log_scaling_alpha)
                return HeadClip.apply(x, weight, scale, module.l2_clip.threshold)
            return HeadClip.apply(x, weight, None, module.threshold)
        if weight is None:
            return original(hidden_states)
        return original(hidden_states, position_ids)

    forward._w7_installed = True
    module.forward = forward


def install_output_gate(module):
    original = module.forward
    if getattr(original, "_w7_installed", False):
        return

    @wraps(original)
    def forward(attn_output, hidden_states):
        if (
            getattr(module, "_inkling_wave5_fused", False)
            and attn_output.is_cuda
            and attn_output.dtype in (torch.bfloat16, torch.float32)
            and attn_output.numel()
        ):
            z = module.gate_proj(hidden_states)
            if z.shape == attn_output.shape:
                inkling_mini.count_dispatch(module, "w7_output_gate")
                return module.linear(OutputGate.apply(attn_output, z))
            return module.linear((attn_output.float() * z.float().sigmoid()).to(attn_output.dtype))
        return original(attn_output, hidden_states)

    forward._w7_installed = True
    module.forward = forward
