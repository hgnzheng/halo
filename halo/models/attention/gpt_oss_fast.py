"""GPT-OSS SFT attention with a packed projection and small-sequence FlashAttention replay."""

from types import MethodType

import torch
import torch.nn.functional as F
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.models.gpt_oss import modeling_gpt_oss

from halo.kernels.gpt_oss_attention import QKV_WIDTHS, ProjectQKV, RotaryQKV
from halo.kernels.gpt_oss_attention_graph import AttentionGraphs
from halo.models.attention.gpt_oss_sinks import SinksPolicy, stamped_sinks_policy
from halo.models.attention.selection import flash_attention_deterministic
from halo.models.gradient_checkpointing import active_recompute_scope

_VARLEN = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
_GRAPH_KWARGS = frozenset(
    (*_VARLEN, "position_ids", "output_router_logits", "use_cache", "is_causal", "deterministic")
)


def _graph_policy(module, x, mask, interface, kwargs):
    if (
        interface is not flash_attention_forward
        or module.config._attn_implementation != "flash_attention_2"
        or module.sinks is not None
        or mask is not None
        or x.size(0) != 1
        or x.size(1) > 4096
        or not x.requires_grad
        or not torch.is_grad_enabled()
        or active_recompute_scope() is not None
        or not kwargs.keys() <= _GRAPH_KWARGS
        or not all(key in kwargs for key in _VARLEN)
    ):
        return None
    # Explicit offsets take precedence over position_ids in the FA2 interface, including
    # packed inputs. Stage the live tensors instead of binding a previous batch's offsets.
    for name in _VARLEN[:2]:
        cu = kwargs[name]
        if not (
            type(cu) is torch.Tensor
            and cu.device == x.device
            and cu.dtype == torch.int32
            and cu.shape == (2,)
            and cu.is_contiguous()
        ):
            return None
    if any(type(kwargs[k]) is not int or kwargs[k] != x.size(1) for k in _VARLEN[2:]):
        return None
    causal = kwargs.get("is_causal", module.is_causal)
    deterministic = kwargs.get("deterministic")
    if deterministic is None:
        deterministic = flash_attention_deterministic()
    if causal is not True or type(deterministic) is not bool:
        return None
    return module.sliding_window, module.scaling, deterministic


def _effective_sinks(module):
    sinks = module.sinks
    if sinks is None:
        return None
    if getattr(module, "_halo_sinks_neutralized", False) and not sinks.requires_grad:
        return None
    return sinks


def _attention(module, interface, packed, ow, ob, cos, sin, mask, kwargs):
    q, k, v = RotaryQKV.apply(packed, cos, sin)
    out, weights = interface(
        module,
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        mask,
        dropout=0.0,
        scaling=module.scaling,
        sliding_window=module.sliding_window,
        s_aux=_effective_sinks(module),
        **kwargs,
    )
    return F.linear(out.reshape(*packed.shape[:-1], -1), ow, ob), weights


def _can_pack(module, x, cos, sin, projections):
    return (
        module.training
        and module.attention_dropout == 0
        and module.head_dim == 64
        and module.config._attn_implementation in ("flash_attention_2", "flash_attention_3", "flash_attention_4")
        and x.is_cuda
        and x.ndim == 3
        and x.numel() > 0
        and x.shape[-1] == 2880
        and cos.shape == sin.shape
        and cos.shape in ((1, x.size(1), 32), (*x.shape[:2], 32))
        and not cos.requires_grad
        and not sin.requires_grad
        and all(
            type(p) is torch.nn.Linear
            and p.bias is not None
            and not (p._forward_hooks or p._forward_pre_hooks or p._backward_hooks or p._backward_pre_hooks)
            for p in projections
        )
        and tuple(p.out_features for p in projections[:3]) == QKV_WIDTHS
        and all(
            type(t) in (torch.Tensor, torch.nn.Parameter)
            and t.device == x.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            for t in (x, cos, sin, *(p.weight for p in projections), *(p.bias for p in projections))
        )
    )


def _forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    x = hidden_states
    cos, sin = position_embeddings
    q, k, v, o = self.q_proj, self.k_proj, self.v_proj, self.o_proj
    if cache is not None or "past_key_values" in kwargs or not _can_pack(self, x, cos, sin, (q, k, v, o)):
        return modeling_gpt_oss.GptOssAttention.forward(
            self, x, position_embeddings, attention_mask, cache=cache, **kwargs
        )

    interface = modeling_gpt_oss.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_gpt_oss.eager_attention_forward
    )
    policy = _graph_policy(self, x, attention_mask, interface, kwargs)
    if policy is not None:
        length = x.size(1)

        def body(inputs, w, b, ow, ob, c, s, cu_q, cu_k):
            metadata = {
                "cu_seq_lens_q": cu_q,
                "cu_seq_lens_k": cu_k,
                "max_length_q": length,
                "max_length_k": length,
                "deterministic": policy[2],
            }
            return _attention(self, interface, F.linear(inputs, w, b), ow, ob, c, s, None, metadata)[0]

        tensors = (
            x,
            q.weight,
            k.weight,
            v.weight,
            q.bias,
            k.bias,
            v.bias,
            o.weight,
            o.bias,
            cos,
            sin,
            kwargs["cu_seq_lens_q"],
            kwargs["cu_seq_lens_k"],
        )
        result = self._halo_attention_graphs.run(policy, body, tensors)
        if result is not None:
            return result, None

    packed = ProjectQKV.apply(x, q.weight, k.weight, v.weight, q.bias, k.bias, v.bias)
    return _attention(self, interface, packed, o.weight, o.bias, cos, sin, attention_mask, kwargs)


def install_gpt_oss_attention(model):
    graphs = AttentionGraphs()
    neutralized = stamped_sinks_policy(model) is SinksPolicy.NEUTRALIZED
    for layer in model.model.layers:
        module = layer.self_attn
        if (
            type(module) is modeling_gpt_oss.GptOssAttention
            and "forward" not in vars(module)
            and module.config._attn_implementation in ("flash_attention_2", "flash_attention_3", "flash_attention_4")
        ):
            module._halo_attention_graphs = graphs
            module._halo_sinks_neutralized = neutralized
            module.forward = MethodType(_forward, module)
