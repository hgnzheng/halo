"""Checkpoint-preserving GPT-OSS decoder integration for full BF16 fine-tuning."""

import functools

from transformers.models.gpt_oss.modeling_gpt_oss import (
    ALL_ATTENTION_FUNCTIONS,
    GptOssAttention,
    GptOssDecoderLayer,
    eager_attention_forward,
)

from halo.kernels.gpt_oss_attention import residual_norm_rope
from halo.models.attention.gpt_oss_sinks import SinksPolicy, stamped_sinks_policy
from halo.models.gradient_checkpointing import patch_layer_forward


def _install_rotary(module):
    original = module.forward

    @functools.wraps(original)
    def forward(hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if not module.training or cache is not None or kwargs.get("past_key_values") is not None:
            return original(hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        shape = (*hidden_states.shape[:-1], -1, module.head_dim)
        q, k, v = (proj(hidden_states).view(shape) for proj in (module.q_proj, module.k_proj, module.v_proj))
        cos, sin = position_embeddings
        _, _, q, k = residual_norm_rope(q=q, k=k, cos=cos, sin=sin)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(module.config._attn_implementation, eager_attention_forward)
        sinks = module.sinks
        if sinks is not None and getattr(module, "_halo_sinks_neutralized", False) and not sinks.requires_grad:
            sinks = None
        out, weights = attention(
            module,
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attention_mask,
            dropout=module.attention_dropout,
            scaling=module.scaling,
            sliding_window=module.sliding_window,
            s_aux=sinks,
            **kwargs,
        )
        return module.o_proj(out.reshape(*hidden_states.shape[:-1], -1).contiguous()), weights

    module.forward = forward


def _install_residual(module):
    original = module.forward

    @functools.wraps(original)
    def forward(hidden_states, residual=None):
        if residual is None:
            return original(hidden_states)
        y, summed, _, _ = residual_norm_rope(hidden_states, residual, module.weight, module.variance_epsilon)
        return y, summed

    module.forward = forward


def _install_decoder(cls):
    original = cls.forward
    if getattr(original, "_halo_residual_norm", False):
        return

    @functools.wraps(original)
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        if (
            not getattr(self, "_halo_fused_block", False)
            or not self.training
            or cache is not None
            or kwargs.get("past_key_values") is not None
        ):
            return original(
                self, hidden_states, attention_mask, position_ids, cache, use_cache, position_embeddings, **kwargs
            )
        attn, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        y, residual = self.post_attention_layernorm(attn, hidden_states)
        out, _ = self.mlp(y)
        return residual + out

    forward._halo_residual_norm = True
    patch_layer_forward(cls, forward)


def install_attention_block(model):
    """Opt individual decoder instances into the checkpointed forward. Leave backend and mask selection intact."""
    neutralized = stamped_sinks_policy(model) is SinksPolicy.NEUTRALIZED
    for layer in model.model.layers:
        if getattr(layer, "_halo_fused_block", False):
            continue
        if not isinstance(layer, GptOssDecoderLayer) or not isinstance(layer.self_attn, GptOssAttention):
            raise TypeError("Expected GPT-OSS decoder layers with native attention")
        _install_decoder(type(layer))
        # Packed FlashAttention already rotates Q/K inside the graph. Keep that forward intact.
        if not hasattr(layer.self_attn, "_halo_attention_graphs"):
            layer.self_attn._halo_sinks_neutralized = neutralized
            _install_rotary(layer.self_attn)
        _install_residual(layer.post_attention_layernorm)
        layer._halo_fused_block = True
