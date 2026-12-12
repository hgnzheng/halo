"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import inkling_mini
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_gate import eligible, fused_gate
from halo.models.families.inkling2_loss import with_mini_loss
from halo.models.families.inkling2_messages import batched_message_read, message_stack, scalar_read, with_message_cache
from halo.models.families.inkling2_trunk import FULL_TRUNK, compile_trunk, residual_attention, shared_qkv
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _can_read_residual(module, block, partial):
    return (
        getattr(module, "_inkling_wave5_fused", False)
        and block.is_cuda
        and partial.is_cuda
        and 1 <= block.shape[-2] + 1 <= 32
        and block.dtype in (torch.bfloat16, torch.float32)
        and partial.dtype in (torch.bfloat16, torch.float32)
        and type(module.norm).__name__ == "Inkling2LoopUnweightedRMSNorm"
        and not module.norm._forward_hooks
        and not module.norm._forward_pre_hooks
        and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    if inkling_mini.options.w6_block and _can_read_residual(self, block_states, partial_block_states):
        from halo.models.families.inkling2_banks import read_residual  # noqa: PLC0415

        queries = self.query.view(-1, partial_block_states.shape[-1])
        if queries.shape[0] in (1, 3, 4):
            return read_residual(self, block_states, partial_block_states, queries).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    if FULL_TRUNK and torch.compiler.is_compiling():
        return residual_attention(stacked_states, queries).unbind(-2)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _gate_mix(hidden, message, forget, gain):
    return (1 - forget.tanh()) * hidden + gain.tanh() * message


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    if (
        getattr(self, "_inkling_wave5_fused", False)
        and inkling_mini.options.w6_gate
        and hidden_states.is_cuda
        and hidden_states.shape == message.shape
        and hidden_states.numel()
        and hidden_states.shape[-1] <= 8192
        and hidden_states.dtype in (torch.float32, torch.bfloat16)
        and message.dtype in (torch.float32, torch.bfloat16)
        and self.forget_gate_proj.weight.shape[0] == self.message_gate_proj.weight.shape[0] == hidden_states.shape[-1]
    ):
        from halo.models.families.inkling2_gate import w6_message_gate  # noqa: PLC0415 (optional Triton kernels)

        inkling_mini.count_dispatch(self, "message_gate")
        return w6_message_gate(self, hidden_states, message)
    if (inkling_mini.options.triton_gate or inkling_mini.options.cuda_graph) and eligible(
        self, hidden_states, message
    ):
        # The regional graph owns these launches, including its backward.
        standalone_graph = inkling_mini.options.cuda_graph and not getattr(self, "_halo_capture_trunk", False)
        return fused_gate(self, hidden_states, message, standalone_graph)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget = _gate_projection(self.forget_gate_proj, gate_hidden_states)
    gain = _gate_projection(self.message_gate_proj, gate_hidden_states)
    return _gate_mix(hidden_states, message, forget, gain)


_compiled_message_attention = compile_trunk(residual_attention) if FULL_TRUNK else None


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if inkling_mini.options.w6_message and _can_read_residual(self, block_states, partial_block_states):
        from halo.models.families.inkling2_banks import read_messages  # noqa: PLC0415

        return read_messages(self, block_states, partial_block_states, loop_layer_idx, inkling_mini.options.w6_batch)
    stacked_states = message_stack(self.norm, block_states, partial_block_states, loop_layer_idx)
    queries = self.query[loop_layer_idx].float()
    if FULL_TRUNK and getattr(self, "_halo_capture_trunk", False) and self.training:
        return _compiled_message_attention(stacked_states, queries)
    opts = inkling_mini.options
    if opts.batch_msg_read > 1 and (not opts.loop_graph or getattr(self, "_inkling_wave5_fused", False)):
        result = batched_message_read(self, stacked_states, queries, loop_layer_idx, opts.batch_msg_read)
        if result is not None:
            return result
    return scalar_read(stacked_states, queries)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        if (
            getattr(self, "_halo_capture_trunk", False)
            and self.training
            and relative_states.is_cuda
            and relative_states.ndim == 4
            and relative_states.numel()
            and relative_states.shape[-1] == 16
            and relative_states.dtype == self.proj.dtype == torch.bfloat16
            and type(self.norm).__name__ == "Inkling2LoopScaledL2Clip"
            and type(self.proj) is nn.Parameter
            and not self.proj.requires_grad
            and not self.norm.scale.requires_grad
            and not self.norm._forward_hooks
            and not self.norm._forward_pre_hooks
            and (not torch.is_autocast_enabled("cuda") or torch.get_autocast_dtype("cuda") == torch.bfloat16)
        ):
            from halo.kernels.inkling_trunk import RelativeBank  # noqa: PLC0415 - defer Triton kernels until dispatch

            return RelativeBank.apply(relative_states, self.norm.scale, self.proj, self.norm.threshold)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream, *, compile_mini=False):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""
    compiled = compile_trunk(upstream) if compile_mini else None

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            reader = kwargs.pop("_inkling_reader", None)
            if reader is not None:
                hidden, block, previous, partial = args
                module, index = reader
                args = (hidden, block, module(previous, partial, index))
            entries = kwargs.pop("_inkling_layer_inverses", None)
            if entries is not None:
                from halo.models.families.inkling2_banks import decoder_casts, layer_inverses  # noqa: PLC0415

                x = args[0] if args else kwargs["hidden_states"]
                shared = len(args) == 2 and kwargs.get("messages") is None
                messages = args[2] if len(args) > 2 else kwargs.get("messages")
                casts = decoder_casts(self, x.dtype, has_messages=messages is not None)
                paired = messages is not None and type(self).__name__ in (
                    "Inkling2LoopSlidingLoopDecoderLayer",
                    "Inkling2LoopFullLoopDecoderLayer",
                )
                with layer_inverses(entries, casts, self if paired else None), shared_qkv(attention, shared):
                    return upstream(self, *args, **kwargs)
            if (
                compiled is not None
                and getattr(self, "_halo_capture_trunk", False)
                and self.training
                and self.gradient_checkpointing
                and kwargs.get("cache") is None
            ):
                inputs = args[0] if args else kwargs["hidden_states"]
                for conv in convolutions:
                    conv._inkling_trunk_taps = _layer_crossing_taps(conv, inputs)
                return compiled(self, *args, **kwargs)
            # The LoRA-only graph keeps the original residual and attention reductions.
            if (
                len(args) == 2
                and kwargs.get("messages") is None
                and kwargs.get("cache") is None
                and getattr(attention, "_inkling_qkv", None) is not None
                and args[0].is_cuda
            ):
                with shared_qkv(attention, True):
                    return upstream(self, *args, **kwargs)
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None
                if compiled is not None:
                    convolution._inkling_trunk_taps = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    version = None if position_ids.is_inference() else position_ids._version
    if cache is None or version is None or cache.get("version") != version:
        cache = {"version": version}
        if version is not None:
            setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if position_ids.is_inference():
        return positions_restart(position_ids)
    if restarts is None or restarts[0] != position_ids._version:
        restarts = (position_ids._version, positions_restart(position_ids))
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts[1]


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    ready = getattr(convolution, "_inkling_trunk_taps", None)
    if ready is not None:
        return ready
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        wave6 = getattr(self, "_inkling_wave5_fused", False) and inkling_mini.options.w6_conv
        if (
            (wave6 or inkling_mini.options.conv4)
            and (wave6 or not taps)
            and cache is None
            and kwargs.get("seq_idx") is None
            and type(self).__name__ == "Inkling2LoopShortConvolution"
            and self.conv_kernel_size == 4
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.numel() > 0
            and hidden_states.dtype in (torch.bfloat16, torch.float32)
            and not self.conv1d.weight.requires_grad
            and self.conv1d.bias is None
            and (conv_mask is None or (conv_mask.shape == hidden_states.shape[:2] and not conv_mask.requires_grad))
        ):
            from halo.kernels.inkling_conv import FrozenConv4  # noqa: PLC0415 - defer Triton kernels until dispatch

            positions = self.document_positions if taps else None
            inkling_mini.count_dispatch(self, "short_conv")
            return FrozenConv4.apply(hidden_states, self.conv1d.weight.squeeze(1), conv_mask, positions)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            getattr(self, "_inkling_wave5_fused", False)
            and inkling_mini.options.w7_dynamic_conv
            and cache is None
            and kwargs.get("seq_idx") is None
            and self.conv_kernel_size == 4
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.numel()
            and hidden_states.dtype in (torch.float32, torch.bfloat16)
            and hidden_states.shape[-1] == self.num_heads * 128
            and self.static_weight.shape == (4, hidden_states.shape[-1])
            and not self.static_weight.requires_grad
            and (conv_mask is None or (conv_mask.shape == hidden_states.shape[:2] and not conv_mask.requires_grad))
        ):
            from halo.kernels.inkling_dynamic_conv import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                DynamicConv4,
            )

            dynamic = self.weight_proj(dynamic_input)
            inkling_mini.count_dispatch(self, "w7_dynamic_conv")
            return DynamicConv4.apply(
                hidden_states, self.static_weight, dynamic, conv_mask, self.document_positions if taps else None
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(
            layer, _decoder_layer_forward(layer.forward, compile_mini=FULL_TRUNK and prefix == "Inkling2Loop")
        )


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        if inkling_mini.options.liger_flce or inkling_mini.options.w8_chunked_head:
            head = inkling2_loop_modeling.Inkling2LoopForConditionalGeneration
            patch_layer_forward(
                head, with_mini_loss(head.forward, inkling2_loop_modeling.Inkling2LoopCausalLMOutputWithPast)
            )
        if inkling_mini.options.message_cache:
            text_model = inkling2_loop_modeling.Inkling2LoopTextModel
            patch_layer_forward(text_model, with_message_cache(text_model.forward))
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
