"""Install Gemma 4 attention and router replacements without bypassing gradient checkpointing."""

import logging
from functools import wraps

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.env import env_flag
from halo.kernels.gemma4_attention_policy import ATTENTION_MODE, sliding_plan
from halo.kernels.gemma4_fused_ops import (
    _bf16_router,
    _FusedTopKSoftmaxScale,
    gemma4_fused_apply_rotary_pos_emb,
    gemma4_rope_enabled,
    gemma4_router_enabled,
)
from halo.kernels.gemma4_perf import nvtx_range
from halo.kernels.gemma4_residual import GemmaInputGate, GemmaResidual, warm_residual
from halo.kernels.lowp.gemma4_dense import gemma_dense_stream
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward, scoped_checkpoint_func
from halo.runtime.device_caps import BF16_TARGETS, capability

logger = logging.getLogger(__name__)

_ROPE_PATCHED_ATTR = "_halo_gemma4_rope_patched"
_ROUTER_PATCHED_ATTR = "_halo_gemma4_router_patched"
_ROUTER_ORIG_ATTR = "_halo_gemma4_router_orig_forward"


def _plain(module):
    return not (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hasattr(module, "_hf_hook")
    )


def _eligible(layer, x, emb):
    if not (
        layer.training
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and x.numel()
        and x.shape[-1] == layer.hidden_size <= 4096
        and not torch.compiler.is_compiling()
        and capability(x.device) in BF16_TARGETS
        and layer.layer_scalar.numel() == 1
        and not layer.layer_scalar.requires_grad
        and not env_flag("HALO_OPT_GEMMA4_QUACK_NORM")
    ):
        return False
    norms = [layer.post_feedforward_layernorm]
    if layer.enable_moe_block:
        norms += [layer.post_feedforward_layernorm_1, layer.post_feedforward_layernorm_2]
    if layer.hidden_size_per_layer_input:
        gate = layer.per_layer_input_gate
        if not (
            type(gate) is torch.nn.Linear
            and gate.bias is None
            and _plain(gate)
            and "forward" not in vars(gate)
            and gate.weight.is_contiguous()
            and emb is not None
            and emb.shape == (*x.shape[:-1], gate.out_features)
            and emb.device == x.device
            and emb.dtype == gate.weight.dtype == x.dtype
            and layer.config.hidden_activation == "gelu_pytorch_tanh"
            and _plain(layer.act_fn)
        ):
            return False
        norms.append(layer.post_per_layer_input_norm)
    elif not layer.enable_moe_block:
        return False
    return all(
        type(n).__name__ == "Gemma4RMSNorm"
        and _plain(n)
        and n.with_scale
        and n.eps == layer.config.rms_norm_eps
        and n.weight.dtype == x.dtype
        and n.weight.shape == (layer.hidden_size,)
        and n.weight.is_contiguous()
        for n in norms
    )


def _decoder(layer, hidden, emb, shared_kv_states, position_embeddings, attention_mask, position_ids, cache, **kwargs):
    attn, _ = layer.self_attn(
        hidden_states=layer.input_layernorm(hidden),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        shared_kv_states=shared_kv_states,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    residual = hidden + layer.post_attention_layernorm(attn)
    dense_input = layer.pre_feedforward_layernorm(residual)
    stream = None
    if (
        layer.enable_moe_block
        and hasattr(layer.experts, "_gemma_activation_budget")
        and env_flag("HALO_OPT_GEMMA4_BRANCH_OVERLAP", True)
        and _plain(layer.mlp)
    ):
        stream = gemma_dense_stream(layer.mlp, dense_input)
    routed = wa = wb = None
    try:
        dense = layer.mlp(dense_input) if stream is None else layer.mlp(dense_input, dense_stream=stream)
        if layer.enable_moe_block:
            flat = residual.reshape(-1, residual.shape[-1])
            _, weights, ids = layer.router(flat)
            routed = layer.experts(layer.pre_feedforward_layernorm_2(flat), ids, weights).reshape_as(residual)
            wa = layer.post_feedforward_layernorm_1.weight
            wb = layer.post_feedforward_layernorm_2.weight
    finally:
        if stream is not None:
            torch.cuda.current_stream(residual.device).wait_stream(stream)
    eps = layer.config.rms_norm_eps
    scale = layer.layer_scalar
    factor = torch.ones_like(scale) if layer.hidden_size_per_layer_input else scale
    dispatcher = getattr(layer.experts, "dispatcher", None) if stream is not None else None
    out = GemmaResidual.apply(
        dense,
        routed,
        residual,
        wa,
        wb,
        layer.post_feedforward_layernorm.weight,
        factor,
        eps,
        getattr(layer.mlp, "_halo_graph_pool", None),
        dispatcher is not None and getattr(dispatcher.backend, "buffer", None) is not None,
    )
    if layer.hidden_size_per_layer_input:
        gated = GemmaInputGate.apply(out, layer.per_layer_input_gate.weight, emb)
        out = GemmaResidual.apply(
            layer.per_layer_projection(gated),
            None,
            out,
            None,
            None,
            layer.post_per_layer_input_norm.weight,
            scale,
            eps,
        )
    return out


def _patch_decoder(cls):
    original = cls.forward

    @wraps(original)
    def forward(
        self,
        hidden_states,
        per_layer_input=None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        args = (
            self,
            hidden_states,
            per_layer_input,
            shared_kv_states,
            position_embeddings,
            attention_mask,
            position_ids,
            cache,
        )
        if "past_key_values" in kwargs:
            return original(*args[:-1], **kwargs)
        if not _eligible(self, hidden_states, per_layer_input):
            return original(*args, **kwargs)
        warm_residual(
            hidden_states.device,
            self.hidden_size,
            self.hidden_size_per_layer_input,
            self.enable_moe_block,
            hidden_states.dtype,
            self.config.rms_norm_eps,
            self.layer_scalar.dtype,
        )
        # Replay inside the layer's FSDP hooks. The scope owns DeepEP's original dispatch and combine handles.
        if (
            hidden_states.numel() // self.hidden_size > 8192
            and cache is None
            and not self.gradient_checkpointing
            and active_recompute_scope() is None
            and torch.is_grad_enabled()
            and not self.config.num_kv_shared_layers
            and getattr(getattr(self, "experts", None), "ep_size", 0) == 8
            and not hasattr(self.experts, "_gemma_activation_budget")
            and env_flag("HALO_OPT_GEMMA4_LONG_REPLAY", True)
        ):
            return scoped_checkpoint_func(checkpoint)(_decoder, *args, use_reentrant=False, **kwargs)
        return _decoder(*args, **kwargs)

    patch_layer_forward(cls, forward)


def patch_gemma4_decoder_opts() -> bool:
    """Install the Gemma residual, rotary embedding and router paths once."""
    from transformers.models.gemma4 import modeling_gemma4  # noqa: PLC0415

    changed = False
    if env_flag("HALO_OPT_GEMMA4_RESIDUAL", True) and not getattr(modeling_gemma4, "_halo_residual", False):
        _patch_decoder(modeling_gemma4.Gemma4TextDecoderLayer)
        modeling_gemma4._halo_residual = True
        changed = True
    if gemma4_rope_enabled() and not getattr(modeling_gemma4, _ROPE_PATCHED_ATTR, False):
        if ATTENTION_MODE:
            attention_cls = modeling_gemma4.Gemma4TextAttention
            original_attention = attention_cls.forward

            @wraps(original_attention)
            def attention_forward(self, hidden_states, position_embeddings, attention_mask, *args, **kwargs):
                if not hidden_states.is_cuda or self.config._attn_implementation != "sdpa_flex_sliding":
                    return original_attention(
                        self, hidden_states, position_embeddings, attention_mask, *args, **kwargs
                    )
                from halo.models.attention.sdpa_flex_sliding import (  # noqa: PLC0415 - GPU backend only
                    gemma4_sliding_plan,
                )

                plan = gemma4_sliding_plan(self, hidden_states, attention_mask, args, kwargs)
                token = sliding_plan.set(plan)
                try:
                    return original_attention(
                        self, hidden_states, position_embeddings, attention_mask, *args, **kwargs
                    )
                finally:
                    sliding_plan.reset(token)

            patch_layer_forward(attention_cls, attention_forward)
        modeling_gemma4.apply_rotary_pos_emb = gemma4_fused_apply_rotary_pos_emb
        setattr(modeling_gemma4, _ROPE_PATCHED_ATTR, True)
        logger.debug("Installed Gemma-4 fused Triton RoPE")
        changed = True

    if (
        gemma4_router_enabled()
        and hasattr(modeling_gemma4, "Gemma4TextRouter")
        and not getattr(modeling_gemma4, _ROUTER_PATCHED_ATTR, False)
    ):
        router_cls = modeling_gemma4.Gemma4TextRouter
        orig_router_forward = router_cls.forward
        setattr(router_cls, _ROUTER_ORIG_ATTR, orig_router_forward)

        @nvtx_range("gemma4/router/forward")
        def gemma4_fused_router_forward(self, hidden_states: torch.Tensor):
            if (
                gemma4_router_enabled()
                and hidden_states.is_cuda
                and hidden_states.ndim == 2
                and hidden_states.shape[0] > 0
                and hidden_states.dtype in (torch.bfloat16, torch.float16)
                and self.scale.dtype == hidden_states.dtype
                and not self._forward_hooks
                and not self.norm._forward_hooks
                and not self.proj._forward_hooks
                and not torch.compiler.is_compiling()
                and self.config.top_k_experts == 8
                and not getattr(self.norm, "with_scale", False)
            ):
                # Folding both scales into RMSNorm moves the BF16 rounding points.
                # Even one changed score can route a token to a different expert.
                if hidden_states.dtype == torch.bfloat16:
                    if self.per_expert_scale.is_contiguous() and self.per_expert_scale.dtype in (
                        torch.bfloat16,
                        torch.float32,
                    ):
                        return _bf16_router(self, hidden_states)
                    return orig_router_forward(self, hidden_states)
                if hidden_states.shape[0] < 2048:
                    return orig_router_forward(self, hidden_states)
                normed = F.rms_norm(
                    hidden_states,
                    (self.hidden_size,),
                    self.scale * self.scalar_root_size,
                    self.eps,
                )
                expert_scores = self.proj(normed)
                top_k_weights, top_k_index = _FusedTopKSoftmaxScale.apply(
                    expert_scores, self.per_expert_scale, self.config.top_k_experts
                )
                return None, top_k_weights, top_k_index
            return orig_router_forward(self, hidden_states)

        patch_layer_forward(router_cls, gemma4_fused_router_forward)
        setattr(modeling_gemma4, _ROUTER_PATCHED_ATTR, True)
        logger.debug("Installed Gemma-4 fused Triton router")
        changed = True

    return changed
