"""Dense Muse decoder on local TP weights, inside the FSDP unit's unshard and reduction hooks."""

import functools
from types import MethodType

import torch
import torch.nn.functional as F
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

from halo.distributed.grad_reduce import SumAcrossGroup
from halo.distributed.tensor_parallel.local_linears import runs_local_forward
from halo.distributed.tensor_parallel.muse_glimmer.pointwise import GatedDown, Rotary
from halo.distributed.tensor_parallel.muse_glimmer.projections import AttentionColumns, PairedColumns
from halo.distributed.tensor_parallel.muse_glimmer.replay import DecoderReplay
from halo.distributed.tensor_parallel.muse_glimmer.row_parallel import RowLinear
from halo.distributed.tensor_parallel.muse_glimmer.sequence_parallel import checkpoint_decoder
from halo.kernels.cuda_nvrtc.activation import attention_gate, residual_norm
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.models.gradient_checkpointing import in_backward_pass


def projections(layer):
    a, m = layer.self_attn, layer.mlp
    return a.q_proj, a.k_proj, a.v_proj, a.gate_proj, m.gate_proj, m.up_proj, a.o_proj, m.down_proj


def supports_decoder(layer, mesh):
    if layer.self_attn.attention_dropout or layer.self_attn.head_dim != 128:
        return False
    for i, proj in enumerate(projections(layer)):
        if not (
            runs_local_forward(proj)
            and proj.bias is None
            and proj.weight.device_mesh == mesh
            and proj.weight.placements[0].is_shard(0 if i < 6 else 1)
            and (i >= 6 or getattr(proj, TP_OUTPUT_SHARD_SIZE_ATTR, None) == 2)
        ):
            return False
    return True


def decoder_weights(layer):
    for proj in projections(layer):
        if proj.weight.device_mesh.ndim != 1:
            raise RuntimeError("Run the Muse decoder through its FSDP unit before reading TP weights")
        yield proj.weight.to_local()
    yield layer.input_layernorm.weight
    yield layer.post_attention_layernorm.weight
    yield layer.pre_feedforward_layernorm.weight
    yield layer.post_feedforward_layernorm.weight


def _attention(layer, group, rmsnorm, mask, kwargs, x, weights, rotary):
    a = layer.self_attn
    q, k, v, gate, _, _, out, _, n1, n2, _, _ = weights
    z = rmsnorm(x, n1, eps=layer.input_layernorm.eps, weight_offset=1.0)
    q, k, v, gate = AttentionColumns.apply(group, z, q, k, v, gate)
    shape = (*x.shape[:-1], -1, a.head_dim)
    q = rmsnorm(q.view(shape), eps=a.qk_norm.eps).transpose(1, 2)
    k = rmsnorm(k.view(shape), eps=a.qk_norm.eps).transpose(1, 2)
    v = v.view(shape).transpose(1, 2)
    if (
        rotary
        and q.is_cuda
        and q.dtype == k.dtype == torch.bfloat16
        and a.head_dim == 128
        and len(rotary) == 2
        and all(
            t.ndim == 3
            and t.shape[0] in (1, q.shape[0])
            and t.shape[1:] == q.shape[2:]
            and t.dtype == q.dtype
            and t.device == q.device
            and not t.requires_grad
            and t.stride(-1) == 1
            for t in rotary
        )
    ):
        q, k = Rotary.apply(q, k, *rotary, a.qk_scale_factor)
    else:
        q = q * a.qk_scale_factor
        if rotary:
            q, k = muse.apply_rotary_pos_emb(q, k, *rotary)
    attention = muse.ALL_ATTENTION_FUNCTIONS.get_interface(a.config._attn_implementation, muse.eager_attention_forward)
    y, _ = attention(a, q, k, v, mask, dropout=0.0, scaling=a.scaling, sliding_window=a.sliding_window, **kwargs)
    y = attention_gate(y.reshape_as(gate), gate)
    y = RowLinear.apply(y, out, group) if y.is_cuda else SumAcrossGroup.apply(F.linear(y, out), group)
    return residual_norm(y, x, n2, layer.post_attention_layernorm.eps, rmsnorm)


def _feedforward(layer, group, rmsnorm, weights, x):
    _, _, _, _, g, u, _, down, _, _, n3, n4 = weights
    z = rmsnorm(x, n3, eps=layer.pre_feedforward_layernorm.eps, weight_offset=1.0)
    fp8 = getattr(layer.mlp, "_fp8_down", False)
    g, u = PairedColumns.apply(z, g, u, group, layer.mlp._fp8_columns, fp8)
    if g.is_cuda:
        y = GatedDown.apply(g, u, down, fp8, group)
    else:
        y = SumAcrossGroup.apply(GatedDown.apply(g, u, down), group)
    return residual_norm(y, x, n4, layer.post_feedforward_layernorm.eps, rmsnorm)


def decoder(layer, group, rmsnorm, mask, kwargs, x, weights, rotary):
    """COLLECTIVE over the TP pair. Preserve both sandwich norms, the attention gate and the layer's window."""
    timing = getattr(layer, "_muse_recompute_events", None)
    measure = timing and in_backward_pass()
    if measure:
        timing[0].record()
    x = _attention(layer, group, rmsnorm, mask, kwargs, x, weights, rotary)
    if measure:
        timing[1].record()
    x = _feedforward(layer, group, rmsnorm, weights, x)
    if measure:
        timing[2].record()
    return x


def install_decoder(text, mesh, rmsnorm, graph_length, batch=1):
    if text.config._attn_implementation not in (
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
    ) or not all(supports_decoder(layer, mesh) for layer in text.layers):
        return False
    group = mesh.get_group()
    replay = DecoderReplay(graph_length, batch) if graph_length else None

    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kw
    ):
        auto_positions = kw.pop("_muse_auto_positions", False)
        if (
            not self.training
            or not torch.is_grad_enabled()
            or cache is not None
            or kw.get("use_cache")
            or kw.get("past_key_values") is not None
            or hidden_states.dtype != torch.bfloat16
        ):
            return self._muse_original(hidden_states, position_embeddings, attention_mask, position_ids, cache, **kw)
        # Rotary already consumed the generated positions. FlashAttention would
        # otherwise check every single-row layer for document boundaries on the host.
        if auto_positions:
            position_ids = None
        weights = tuple(decoder_weights(self))
        rotary = position_embeddings or ()
        can_replay = (
            replay is not None
            and self._muse_capture
            and attention_mask is None
            and replay.supports(hidden_states, weights, rotary, kw, auto_positions=auto_positions)
        )
        # A sealed replay can only look up existing graphs. It never calls
        # the Python decoder, even for activation recomputation.
        if (
            can_replay
            and replay.sealed
            and (not hasattr(self, "_muse_segment") or replay.in_decoder and self._muse_segment is not None)
        ):
            fn = None
        else:
            fn = functools.partial(decoder, self, group, rmsnorm, attention_mask)
        if replay is not None and replay.pending is not None:
            if not can_replay or getattr(self, "_muse_segment", None) is None:
                raise RuntimeError("Muse segment lost its second layer")
            return replay.pair(self, fn, hidden_states, weights, rotary, kw)
        if can_replay and getattr(self, "_muse_segment", None) is not None and replay.in_decoder:
            return replay.pair(self, fn, hidden_states, weights, rotary, kw)
        if can_replay and not hasattr(self, "_muse_segment"):
            return replay.run(
                self.self_attn.sliding_window,
                fn,
                hidden_states,
                weights,
                rotary,
                kw,
                recompute=self.gradient_checkpointing,
            )

        # An instance forward bypasses GradientCheckpointingLayer's class wrapper.
        # Checkpoint the math inside the FSDP hooks, never the module call. The
        # FSDP pre-backward hook restores any released weight storage before recompute.
        def run(x):
            return fn(dict(kw, position_ids=position_ids), x, weights, rotary)

        if not self.gradient_checkpointing:
            return run(hidden_states)
        if self._muse_keep_attention:
            hidden_states = _attention(
                self,
                group,
                rmsnorm,
                attention_mask,
                dict(kw, position_ids=position_ids),
                hidden_states,
                weights,
                rotary,
            )
            run = functools.partial(_feedforward, self, group, rmsnorm, weights)
        return checkpoint_decoder(self._gradient_checkpointing_func, run, hidden_states, group)

    text._muse_replay = replay
    for module in text.layers:
        module._muse_capture = False
        module._muse_keep_attention = False
        module._muse_original = module.forward
        module.forward = MethodType(forward, module)
    return True
