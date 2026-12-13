"""Operator replay inside Halo's reentrant checkpoint frames."""

import math
from contextvars import ContextVar
from functools import wraps

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from halo.kernels.nemotron_graph import CHUNK, active_block, timed
from halo.kernels.nemotron_mamba import gated_norm
from halo.models.attention.selection import flash_attention_deterministic, flash_kernel
from halo.models.gradient_checkpointing import active_recompute_scope

# Independent of the cumulative projection, norm and state levels.
STATE_ONLY = -1

# Set only around a single invocation, including its backward re-entry.
mode = ContextVar("nemotron_sac_mode", default=0)


def replay_slot(owner, name, minimum):
    selected = mode.get()
    if selected == STATE_ONLY:
        if name != "state":
            return None
    elif selected < minimum:
        return None
    scope = active_recompute_scope()
    if scope is None and selected == 4 and name == "state":
        # A retained eager mixer also needs its FP32 boundary state during backward.
        return {}
    if scope is None or not scope.grad_enabled:
        return None
    return scope.slot(owner, name)


class ReplayLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, value):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        return value

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        g = grad.reshape(-1, grad.size(-1))
        dx = grad @ w.to(grad.dtype)
        dw = g.T @ x.reshape(-1, x.size(-1)).to(grad.dtype)
        return dx.to(x.dtype), dw.to(w.dtype), g.sum(0) if ctx.has_bias else None, None


def _qkv(x, query, key, value):
    return tuple(torch.nn.functional.linear(x, w) for w in (query, key, value))


def _packed_attention(x, query, key, value, output, q_offsets, k_offsets, scale, deterministic):
    q, k, v = (t.flatten(0, 1).view(-1, t.size(-1) // 128, 128) for t in _qkv(x, query, key, value))
    # The row length bounds every packed document. Its live offsets, not a
    # Python maximum from the capture step, define which pairs are causal.
    context = flash_kernel("flash_attention_2")(
        q,
        k,
        v,
        q_offsets,
        k_offsets,
        x.size(1),
        x.size(1),
        softmax_scale=scale,
        causal=True,
        deterministic=deterministic,
    )
    return torch.nn.functional.linear(context.reshape(*x.shape[:2], -1), output)


def install_attention(module, projections):
    original = module.forward
    allowed = {
        "position_ids",
        "use_cache",
        "cu_seq_lens_q",
        "cu_seq_lens_k",
        "max_length_q",
        "max_length_k",
        "seq_idx",
        "output_attentions",
        "num_items_in_batch",
    }

    @wraps(original)
    def forward(hidden_states, attention_mask=None, cache=None, **kwargs):
        graph = active_block.get()
        q, k = kwargs.get("cu_seq_lens_q"), kwargs.get("cu_seq_lens_k")
        if (
            graph is not None
            and module.training
            and module.is_causal
            and not module.attention_dropout
            and module.head_dim == 128
            and module.config._attn_implementation == "flash_attention_2"
            and attention_mask is None
            and cache is None
            and not kwargs.get("use_cache")
            and not kwargs.get("output_attentions")
            and not kwargs.keys() - allowed
            and all(
                isinstance(t, torch.Tensor) and t.ndim == 1 and t.dtype == torch.int32 and t.is_contiguous()
                for t in (q, k)
            )
            and q.shape == k.shape
            and hidden_states.shape[:2] == graph.shape
        ):
            args = (hidden_states, *(proj.weight for proj in projections), module.o_proj.weight, q, k)
            result = graph.run(_packed_attention, args, (module.scaling, flash_attention_deterministic()))
            if result is not None:
                return result, None
        return original(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)

    module.forward = forward


def install_projection(linear, projections=(), index=0):
    original = linear.forward

    @wraps(original)
    def forward(x):
        graph = active_block.get()
        if graph is not None and projections:
            if index == 0:
                values = graph.run(_qkv, (x, *(proj.weight for proj in projections)))
                if values is not None:
                    graph.pending = (x, values)
            if graph.pending is not None and graph.pending[0] is x:
                return graph.pending[1][index]
        slot = replay_slot(linear, "projection", 1)
        if slot is not None and "value" in slot:
            return ReplayLinear.apply(x, linear.weight, linear.bias, slot["value"])
        value = timed("projection", original, x)
        if slot is not None:
            slot["value"] = value.detach()
        return value

    linear.forward = forward


class ReplayNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, group, value):
        ctx.save_for_backward(x, gate, weight)
        ctx.eps, ctx.group = eps, group
        return value

    @staticmethod
    def backward(ctx, grad):
        x, gate, weight = ctx.saved_tensors
        z = gate.float()
        sigmoid = torch.sigmoid(z)
        silu = z * sigmoid
        v = (x.float() * silu).unflatten(-1, (-1, ctx.group))
        inv = (v.square().mean(-1, keepdim=True) + ctx.eps).rsqrt()
        norm = v * inv
        gn = (grad.float() * weight.float()).reshape_as(v)
        dv = ((gn - norm * (gn * norm).mean(-1, keepdim=True)) * inv).flatten(-2)
        dw = (grad.float() * norm.flatten(-2)).reshape(-1, weight.numel()).sum(0)
        return dv * silu, dv * x * sigmoid * (1 + z * (1 - sigmoid)), dw, None, None, None


def install_norm(module):
    original = module.forward

    @wraps(original)
    def forward(x, gate):
        slot = replay_slot(module, "normalized", 2)
        if slot is not None and "value" in slot:
            if (
                x.is_cuda
                and slot["value"].dtype == torch.bfloat16
                and x.dtype == torch.float32
                and module.group_size == 512
            ):
                return gated_norm(x, gate, module.weight, module.variance_epsilon, module.group_size, slot["value"])
            return ReplayNorm.apply(x, gate, module.weight, module.variance_epsilon, module.group_size, slot["value"])
        value = timed("norm", original, x, gate)
        if slot is not None:
            slot["value"] = value.detach()
        return value

    module.forward = forward


def attention_policy(context, op, *args, **kwargs):
    name = op._schema.name
    # Only cache linear projections and FlashAttention, whose backward context is linear in length.
    if name in ("aten::mm", "aten::addmm") or ("flash" in name and "backward" not in name):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


class AttentionTimer(TorchDispatchMode):
    """Time the same operator set that attention SAC saves."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if attention_policy(None, func) == CheckpointPolicy.MUST_SAVE:
            return timed("attention", func, *args, **kwargs)
        return func(*args, **kwargs)


def fits_activation_budget(hidden, shape):
    """Packing may change the layout. Every partial scan chunk still needs a full boundary state."""
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        return False
    batch, length = hidden.shape[:2]
    return 0 < batch * length <= math.prod(shape) and batch * math.ceil(length / CHUNK) <= shape[0] * math.ceil(
        shape[1] / CHUNK
    )


def operator_checkpoint(original, layer, kind, selected, batch, graph=None):
    @wraps(original)
    def wrapped(function, *args, **kwargs):
        if not batch.allows(layer, args[0] if args else kwargs.get("hidden_states")):
            return original(function, *args, **kwargs)
        layer._nemotron_sac_calls = getattr(layer, "_nemotron_sac_calls", 0) + 1
        if selected == 4:
            token = mode.set(selected)
            block = active_block.set(graph)
            try:
                return function(*args, **kwargs)
            finally:
                if graph is not None:
                    graph.pending = None
                active_block.reset(block)
                mode.reset(token)
        if kind == "attention" and selected == 2:
            # Attention alone has no EP collectives. Non-reentrant SAC retains FlashAttention's
            # returned LSE/RNG context while autograd reconstructs its backward.
            return checkpoint(
                function,
                *args,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(attention_policy),
                **kwargs,
            )

        def with_mode(*inputs, **options):
            token = mode.set(selected)
            try:
                return function(*inputs, **options)
            finally:
                mode.reset(token)

        return original(with_mode, *args, **kwargs)

    return wrapped
