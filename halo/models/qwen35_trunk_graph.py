"""CUDA graphs for fixed-size regions of checkpointed Qwen3.5 EP layers."""

import logging
from collections import Counter
from copy import copy
from functools import partial, wraps
from threading import Lock
from types import SimpleNamespace
from weakref import ref

import torch
import torch.nn.functional as F
from torch.nn.modules import module as hooks
from transformers.integrations.flash_attention import flash_attention_forward
from transformers.utils.deprecation import deprecate_kwarg

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.qwen35_replay_graph import (
    BorrowedResidual,
    _bytes,
    capture_rejected,
    clone_graph_outputs,
    copy_graph_tensors,
    decoder_replay_graphs,
    segment_graphs,
    segment_shape,
)
from halo.kernels.qwen35_router_graph import _select
from halo.models.gated_delta_recompute import (
    _Qwen35ZeroCenteredRMSNormFn,
    can_join_qwen35_residual,
    gdn_recompute_handoff_enabled,
    qwen35_residual_norm,
    qwen35_rmsnorm_forward,
)
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.runtime.device_caps import memory_snapshot

logger = logging.getLogger(__name__)


def _trunk_input_budget(flag="HALO_OPT_HF_EXTENDED_GRAPHS"):
    # Bound the BF16 residual slab before the per-capture workspace check.
    return (32 if env_flag(flag, True) else 8) << 20


def _original(x, *, input_budget=None):
    if (
        segment_graphs.trial is not None
        or torch.is_grad_enabled()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or type(x) not in (torch.Tensor, torch.nn.Parameter)
        or not x.is_contiguous()
        or x.ndim != 3
        or x.shape[-1] != 2048
        or torch.is_inference_mode_enabled()
        or not env_flag("HALO_OPT_QWEN35_TRUNK_GRAPHS", True)
    ):
        return False
    if not 0 < x.nbytes <= (_trunk_input_budget() if input_budget is None else input_budget):
        _trunks.stats["reject_token_limit"] += 1
        return False
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled or scope.is_recompute:
        _trunks.stats["reject_scope"] += 1
        return False
    return True


def _unhooked(module):
    hooked = (
        "forward" in module.__dict__
        or module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
    )
    if hooked:
        _trunks.stats["reject_hooks"] += 1
    return not hooked


def _plain_linear(module):
    return type(module) is torch.nn.Linear and module.bias is None and _unhooked(module)


def _norm_epsilon(module):
    if type(module).forward is not qwen35_rmsnorm_forward or not _unhooked(module):
        return None
    return getattr(module, "variance_epsilon", getattr(module, "eps", None))


def _norm(x, weight, eps):
    # Run the same width/row-dependent native or Triton implementation as the live module.
    return qwen35_rmsnorm_forward(SimpleNamespace(weight=weight, variance_epsilon=eps), x)


class _Segment:
    """One private graph pool. Bound parameters are validated before each use."""

    def __init__(self, fn, inputs, stream, bound):
        self.bound = {i: (ref(inputs[i]), inputs[i].data_ptr()) for i in bound}
        self.dynamic = tuple(i for i in range(len(inputs)) if i not in self.bound)
        self.staging = tuple(inputs[i].detach().clone(memory_format=torch.contiguous_format) for i in self.dynamic)
        staged = iter(self.staging)
        args = tuple(x.detach() if i in self.bound else next(staged) for i, x in enumerate(inputs))
        self.graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        # A cached eager autocast of a resident FP32 weight could otherwise become a
        # captured constant. The graph must read the live parameter on every replay.
        with torch.autocast(
            "cuda",
            enabled=torch.is_autocast_enabled("cuda"),
            dtype=torch.get_autocast_dtype("cuda"),
            cache_enabled=False,
        ):
            with torch.cuda.stream(stream):
                fn(*args)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = fn(*args)
        self.stage_bytes = _bytes(self.staging)
        self.bound_bytes = _bytes(inputs) - self.stage_bytes
        self.output_bytes = _bytes(self.outputs)

    def matches(self, inputs):
        # The FSDP parameter object can survive a storage swap. Conversely, the
        # allocator can return a previous address to a different parameter.
        return all(owner() is inputs[i] and ptr == inputs[i].data_ptr() for i, (owner, ptr) in self.bound.items())

    def run(self, inputs, stats, consume):
        sources = tuple(inputs[i] for i in self.dynamic)
        if len(sources) > 1 and env_flag("HALO_OPT_HF_WIDE_GRAPH"):
            copy_graph_tensors(self.staging, sources)
        elif len(sources) == 1 or any(x.dtype != sources[0].dtype or not x.is_contiguous() for x in sources):
            for dest, src in zip(self.staging, sources, strict=True):
                dest.copy_(src)
        elif sources:
            torch._foreach_copy_(self.staging, sources)
        self.graph.replay()
        stats.update(hit=1, staged_bytes=self.stage_bytes, bound_bytes=self.bound_bytes)
        if consume is not None:
            # Only the stock no-grad FA2 call borrows Q/K/V/gate. Its last read and
            # the next replay are ordered on the owner stream, and its result owns storage.
            stats["borrowed_bytes"] += self.output_bytes
            return consume(*self.outputs)
        stats["cloned_bytes"] += self.output_bytes
        return clone_graph_outputs(self.outputs)


class TrunkGraphs:
    """Bounded per-segment captures; a shared staged entry serves unbound FSDP layers."""

    def __init__(self):
        self.devices = {}
        self.lock = Lock()
        self.stats = Counter()

    def run(self, name, policy, inputs, fn, *, consume=None):
        device = inputs[0].device
        self.stats["attempt"] += 1
        if (
            device.type != "cuda"
            or torch.is_grad_enabled()
            or any(
                type(x) not in (torch.Tensor, torch.nn.Parameter)
                or x.device != device
                or x.layout != torch.strided
                or x.dtype not in (torch.bfloat16, torch.float32)
                or x.is_conj()
                or x.is_neg()
                for x in inputs
            )
        ):
            self.stats["reject_inputs"] += 1
            return None
        with self.lock, torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                self.stats["reject_nested"] += 1
                return None
            stream = torch.cuda.current_stream()
            state = self.devices.get(device)
            if state is None:
                state = stream, torch.cuda.Stream(), {}, {}
                self.devices[device] = state
            owner, capture_stream, segments, retry = state
            if stream != owner:
                self.stats["reject_stream"] += 1
                return None
            key = (
                policy,
                tuple((x.shape, x.stride(), x.dtype) for x in inputs),
                torch.is_autocast_enabled("cuda"),
                torch.get_autocast_dtype("cuda"),
                torch.are_deterministic_algorithms_enabled(),
                torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            )
            entries = segments.setdefault(name, [])
            same = [graph for saved, graph in entries if saved == key]
            for graph in same:
                if graph.matches(inputs):
                    return graph.run(inputs, self.stats, consume)
            improved = env_flag("HALO_OPT_HF_EXTENDED_GRAPHS", True)
            if len(entries) >= (4 if improved else 1):
                self.stats["reject_signature"] += 1
                return None
            if retry.get(name, 0) > 0:
                retry[name] -= 1
                self.stats["reject_memory"] += 1
                return None
            # Bind the first layer's resident parameters. A second layer with the
            # same shape or an FSDP storage swap uses one shared staged capture.
            bound = (
                tuple(i for i, x in enumerate(inputs) if isinstance(x, torch.nn.Parameter))
                if improved and not same
                else ()
            )
            estimate = (256 << 20) + 4 * _bytes(inputs)
            graph = None
            if memory_snapshot().fresh >= estimate:
                try:
                    graph = _Segment(fn, inputs, capture_stream, bound)
                except torch.OutOfMemoryError:
                    self.stats["oom"] += 1
                except RuntimeError as exc:
                    if not capture_rejected(exc):
                        raise
                    self.stats["capture_error"] += 1
                    logger.warning("Qwen %s capture rejected: %s", name, exc)
                if graph is not None and memory_snapshot().fresh == 0:
                    graph = None
            if graph is None:
                self.stats["reject_memory"] += 1
                retry[name] = 64
                return None
            entries.append((key, graph))
            self.stats["captures"] += 1
            logger.info(
                "Captured Qwen %s graph for %s on %s (%d bound bytes)",
                name,
                inputs[0].shape,
                device,
                graph.bound_bytes,
            )
            return graph.run(inputs, self.stats, consume)

    def clear(self):
        with self.lock:
            for owner, _, _, _ in self.devices.values():
                owner.synchronize()
            self.devices.clear()
            self.stats.clear()


_trunks = TrunkGraphs()


def shared_expert_graph(shared, gate, x):
    if not _original(x) or not _unhooked(shared) or type(shared).__dict__.get("_halo_liger_patched_role") != "glu_mlp":
        return None
    combine = getattr(shared, "_halo_glu_mul", None)
    if type(combine) is not GluCombine:
        return None
    layers = (shared.gate_proj, shared.up_proj, shared.down_proj, gate)
    if not all(_plain_linear(layer) for layer in layers):
        return None

    def shared_output(x, w_gate, w_up, w_down, w_scale):
        product = combine(F.linear(x, w_gate), F.linear(x, w_up))
        return (F.linear(product, w_down) * torch.sigmoid(F.linear(x, w_scale)),)

    outputs = _trunks.run(
        "shared", (combine, fused_glu_enabled()), (x, *(layer.weight for layer in layers)), shared_output
    )
    return outputs[0] if outputs is not None else None


def _attention_forward(modeling, original):
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @wraps(original)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        x = hidden_states
        if _original(x) and cache is None and self.config._attn_implementation == "flash_attention_2":
            eps_q, eps_k = _norm_epsilon(self.q_norm), _norm_epsilon(self.k_norm)
            if (
                eps_q is not None
                and eps_k is not None
                and all(_plain_linear(layer) for layer in (self.q_proj, self.k_proj, self.v_proj))
            ):
                head = self.head_dim
                rotary = modeling.apply_rotary_pos_emb

                def project(x, cos, sin, qw, kw, vw, qn, kn):
                    shape = (*x.shape[:-1], -1, head)
                    q, gate = F.linear(x, qw).view(*x.shape[:-1], -1, 2 * head).chunk(2, dim=-1)
                    q = _norm(q.view(shape), qn, eps_q).transpose(1, 2)
                    k = _norm(F.linear(x, kw).view(shape), kn, eps_k).transpose(1, 2)
                    v = F.linear(x, vw).view(shape).transpose(1, 2)
                    q, k = rotary(q, k, cos, sin)
                    return q, k, v, gate.reshape(*x.shape[:-1], -1)

                policy = (
                    head,
                    eps_q,
                    eps_k,
                    rotary,
                    env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True),
                    env_flag("HALO_OPT_HF_QUACK_RMS"),
                )
                inputs = (
                    x,
                    *position_embeddings,
                    self.q_proj.weight,
                    self.k_proj.weight,
                    self.v_proj.weight,
                    self.q_norm.weight,
                    self.k_norm.weight,
                )
                interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
                    self.config._attn_implementation, modeling.eager_attention_forward
                )

                def attend(q, k, v, gate):
                    attn, weights = interface(
                        self,
                        q,
                        k,
                        v,
                        attention_mask,
                        dropout=self.attention_dropout if self.training else 0.0,
                        scaling=self.scaling,
                        **kwargs,
                    )
                    result = attn.reshape(*x.shape[:-1], -1).contiguous() * torch.sigmoid(gate)
                    return result, weights

                borrow = interface is flash_attention_forward and env_flag("HALO_OPT_HF_EXTENDED_GRAPHS", True)
                out = _trunks.run("attention", policy, inputs, project, consume=attend if borrow else None)
                if out is not None:
                    result, weights = out if borrow else attend(*out)
                    return self.o_proj(result), weights
        return original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)

    return forward


def _rectangular_replay(layer, x, joined, *, existing_only=False, forward_only=False, spec_only=False):
    gdn = layer.linear_attn
    factory = getattr(type(gdn).forward, "_halo_rectangular_body", None)
    gdn_body = factory() if factory is not None else None
    if gdn_body is None or not _unhooked(gdn) or x.shape[1] <= 1 or gdn.A_log.ndim != 1 or gdn.dt_bias.ndim != 1:
        return None
    input_eps = _norm_epsilon(layer.input_layernorm)
    post_eps = _norm_epsilon(layer.post_attention_layernorm)
    projections = (gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a, gdn.out_proj)
    conv, norm = gdn.conv1d, gdn.norm
    if (
        input_eps is None
        or post_eps is None
        or not all(_plain_linear(m) for m in projections)
        or type(conv) is not torch.nn.Conv1d
        or conv.bias is not None
        or not _unhooked(conv)
        or not _unhooked(norm)
        or getattr(norm, "bias", None) is not None
        or list(norm.named_buffers())
        or tuple(dict(norm.named_parameters())) != ("weight",)
        or type(norm).__name__ not in ("FusedRMSNormGated", "Qwen3_5MoeRMSNormGated")
    ):
        return None
    config = {
        "head_k_dim": gdn.head_k_dim,
        "head_v_dim": gdn.head_v_dim,
        "key_dim": gdn.key_dim,
        "value_dim": gdn.value_dim,
        "activation": gdn.activation,
    }

    def body(hidden, input_w, post_w, qkv, z, b, a, out, conv_w, gate_w, a_log, dt_bias):
        # This shell exists only during capture. No rebinding on a module visible to FSDP.
        gate = copy(norm)
        gate._parameters = {**norm._parameters, "weight": gate_w}
        mixer = SimpleNamespace(
            **config,
            in_proj_qkv=partial(F.linear, weight=qkv),
            in_proj_z=partial(F.linear, weight=z),
            in_proj_b=partial(F.linear, weight=b),
            in_proj_a=partial(F.linear, weight=a),
            out_proj=partial(F.linear, weight=out),
            conv1d=SimpleNamespace(weight=conv_w, bias=None),
            norm=gate,
            A_log=a_log,
            dt_bias=dt_bias,
        )
        mixed = gdn_body(mixer, _norm(hidden, input_w, input_eps), {}, core_graph=False)
        if joined:
            return _Qwen35ZeroCenteredRMSNormFn.apply(hidden, post_w, post_eps, mixed)
        residual = hidden + mixed
        return residual, _norm(residual, post_w, post_eps)

    policy = (
        gdn_body,
        tuple(config.values()),
        type(norm).forward,
        getattr(norm, "eps", None),
        getattr(norm, "variance_epsilon", None),
        getattr(norm, "activation", None),
        input_eps,
        post_eps,
        joined,
        env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True),
        env_flag("HALO_OPT_HF_QUACK_RMS"),
        env_flag("HALO_OPT_HF_GDN_FUSION"),
        env_flag("HALO_OPT_HF_PACK_BETA"),
        env_flag("HALO_OPT_HF_CONV_QKV"),
        env_flag("HALO_OPT_HF_CHUNK_NORM"),
        env_flag("HALO_OPT_HF_LAYER_STATES"),
        env_flag("HALO_OPT_HF_GDN_TILED"),
        env_flag("HALO_OPT_GDN_PAIRED_L2NORM", True),
        env_flag("HALO_OPT_GDN_DIRECT_WRITE", True),
        env_flag("HALO_OPT_GDN_FUSED_BACKWARD", True),
        env_flag("HALO_OPT_GDN_FUSED_BACKWARD_2K"),
        env_flag("HALO_TRITON_GATED_BWD_BF16", True),
    )
    inputs = (
        x,
        layer.input_layernorm.weight,
        layer.post_attention_layernorm.weight,
        *(m.weight for m in projections),
        conv.weight,
        norm.weight,
        gdn.A_log,
        gdn.dt_bias,
    )
    if spec_only:
        return policy, body, inputs
    return decoder_replay_graphs.run(
        policy,
        body,
        inputs,
        existing_only=existing_only,
        forward_only=forward_only,
        borrow_residual=forward_only and env_flag("HALO_OPT_HF_EXTENDED_GRAPHS", True),
    )


def _attention_segment(modeling, layer, x, position_embeddings, joined):
    attn = layer.self_attn
    name = attn.config._attn_implementation
    if name != "flash_attention_2" or attn.attention_dropout or not _unhooked(attn):
        return None
    interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(name, modeling.eager_attention_forward)
    if interface is not flash_attention_forward or not attn.is_causal or position_embeddings is None:
        return None
    projections = attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj
    norms = layer.input_layernorm, layer.post_attention_layernorm, attn.q_norm, attn.k_norm
    eps = tuple(_norm_epsilon(module) for module in norms)
    if None in eps or not all(_plain_linear(module) for module in projections):
        return None
    rotary = modeling.apply_rotary_pos_emb
    head = attn.head_dim
    scale = attn.scaling

    def body(hidden, cos, sin, qw, kw, vw, ow, iw, pw, qn, kn):
        states = _norm(hidden, iw, eps[0])
        shape = (*states.shape[:-1], -1, head)
        q, gate = F.linear(states, qw).view(*states.shape[:-1], -1, head * 2).chunk(2, dim=-1)
        q = _norm(q.view(shape), qn, eps[2]).transpose(1, 2)
        k = _norm(F.linear(states, kw).view(shape), kn, eps[3]).transpose(1, 2)
        v = F.linear(states, vw).view(shape).transpose(1, 2)
        q, k = rotary(q, k, cos, sin)
        # Each row is a separate causal sequence. Positions have
        # already entered via cos and sin. No device-side packing test in FA2.
        values, _ = interface(attn, q, k, v, None, dropout=0.0, scaling=scale)
        gate = gate.reshape(*states.shape[:-1], -1)
        mixed = F.linear(values.reshape_as(gate).contiguous() * torch.sigmoid(gate), ow)
        if joined:
            return _Qwen35ZeroCenteredRMSNormFn.apply(hidden, pw, eps[1], mixed)
        residual = hidden + mixed
        return residual, _norm(residual, pw, eps[1])

    policy = (head, scale, rotary, eps, joined, env_flag("HALO_OPT_HF_QUACK_RMS"),
              env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True))
    return policy, body, (x, *position_embeddings, *(m.weight for m in (*projections, *norms)))


def _post_combine(mlp, x, routed, residual, *, existing_only, forward_only):
    shared = getattr(mlp, mlp._shared_expert_attr)
    combine = getattr(shared, "_halo_glu_mul", None)
    if (
        type(combine) is GluCombine
        and type(shared).__dict__.get("_halo_liger_patched_role") == "glu_mlp"
        and _unhooked(shared)
    ):
        projections = shared.gate_proj, shared.up_proj, shared.down_proj, mlp.shared_expert_gate
        if all(_plain_linear(m) for m in projections):

            def finish(states, experts, skip, wg, wu, wd, ws):
                hidden = combine(F.linear(states, wg), F.linear(states, wu))
                common = F.linear(hidden, wd) * torch.sigmoid(F.linear(states, ws))
                return (skip + (experts + common),)

            outputs = segment_graphs.run(
                ("post", combine, fused_glu_enabled()), finish,
                (x, routed, residual, *(m.weight for m in projections)),
                existing_only=existing_only, forward_only=forward_only,
            )
            if outputs is not None:
                return outputs[0]
    return residual + (routed + mlp._shared_expert_output(x))


def _decoder_segments(modeling, layer, x, positions, scope, slot):
    mlp = layer.mlp
    select = getattr(mlp, "segment_router_inputs", None)
    if select is None or not _unhooked(mlp) or env_flag("HALO_EP_SHARED_OVERLAP"):
        return None
    routing = select(x)
    if routing is None:
        return None
    joined = can_join_qwen35_residual(x, x, layer.post_attention_layernorm.weight)
    if layer.block_type == "linear_attention":
        spec = _rectangular_replay(layer, x, joined, spec_only=True)
    elif layer.block_type == "full_attention":
        spec = _attention_segment(modeling, layer, x, positions, joined)
    else:
        return None
    if spec is None:
        return None
    policy, body, inputs = spec
    weight, bias, top_k = routing

    def project_and_route(*args):
        residual, states = body(*args[:-2])
        indices, weights = _select(states.flatten(0, 1), args[-2], args[-1], top_k)
        return residual, states, indices, weights

    existing_only = scope is None or (
        getattr(layer, "_halo_price_eager_activations", False) and segment_graphs.trial != "capture"
    )
    forward_only = not torch.is_grad_enabled()
    outputs = segment_graphs.run(
        (layer.block_type, policy, top_k), project_and_route, (*inputs, weight, bias),
        existing_only=existing_only, forward_only=forward_only,
    )
    if outputs is None:
        return None
    residual, states, indices, weights = outputs
    if slot is not None and not scope.is_recompute:
        # A replay miss on backward must still be able to take the eager path.
        slot["joined"] = joined
        if layer.block_type == "linear_attention" and env_flag("HALO_OPT_GDN_CUDA_GRAPH", True) and gdn_recompute_handoff_enabled():
            scope.slot(layer.linear_attn, "gdn_cuda_graph")
    routed = mlp(states, decoder_route=(indices, weights))
    return _post_combine(mlp, states, routed, residual, existing_only=existing_only, forward_only=forward_only)


def _dense_arguments(x, position_ids, kwargs):
    # A single-document collator can also supply a two-entry varlen descriptor.
    # Never drop a packed row, sequence index, or a custom attention option.
    plain = {k: v for k, v in kwargs.items() if v is not None and not (
        k in ("use_cache", "output_attentions", "output_router_logits") and v is False
    )}
    if not plain:
        return position_ids is None or segment_graphs.single_document
    return (
        x.size(0) == 1
        and set(plain) == {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"}
        and all(isinstance(plain[k], int) and plain[k] == x.size(1) for k in ("max_length_q", "max_length_k"))
        and all(isinstance(plain[k], torch.Tensor) and plain[k].shape == (2,) for k in ("cu_seq_lens_q", "cu_seq_lens_k"))
    )


def _decoder_forward(modeling, original):
    @deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
    @wraps(original)
    def forward(
        self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, cache=None, **kwargs
    ):
        norm = self.post_attention_layernorm
        scope = active_recompute_scope()
        slot = scope.slot(self, "joined_residual_norm") if scope is not None and scope.grad_enabled else None
        trial = segment_graphs.trial
        if trial and self.training and segment_graphs.input_shape is None:
            segment_graphs.input_shape = tuple(hidden_states.shape[:2])
        graphs = trial is None and env_flag("HALO_OPT_HF_REPLAY_GRAPHS", True) and not getattr(
            self, "_halo_price_eager_activations", False
        )
        if (
            trial != "eager"
            and env_flag("HALO_OPT_HF_REPLAY_GRAPHS", True)
            and env_flag("HALO_OPT_HF_SEGMENTS")
            and env_flag("HALO_OPT_HF_LAYER_STATES")
            and self.training and cache is None and attention_mask is None
            and hidden_states.is_cuda and hidden_states.ndim == 3 and hidden_states.shape[-1] == 2048
            and hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
            and segment_shape(*hidden_states.shape[:2], segment_graphs.pool_limit)
            and ((slot is not None and scope.is_recompute == torch.is_grad_enabled())
                 or (scope is None and getattr(self, "_halo_unchecked_graph", False)
                     and not self.gradient_checkpointing and torch.is_grad_enabled()))
            and _dense_arguments(hidden_states, position_ids, kwargs)
        ):
            result = _decoder_segments(modeling, self, hidden_states, position_embeddings, scope, slot)
            if result is not None:
                return result
            # Avoid allocating an additional decoder pool after a segment miss.
            graphs = False
        if (
            graphs
            and scope is None
            and getattr(self, "_halo_unchecked_graph", False)
            and self.training
            and torch.is_grad_enabled()
            and not self.gradient_checkpointing
            and self.block_type == "linear_attention"
            and attention_mask is None
            and cache is None
            and hidden_states.is_cuda
            and hidden_states.ndim == 3
            and hidden_states.shape[-1] == 2048
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.shape[1] > 1
            and hidden_states.nbytes <= _trunk_input_budget()
            and hidden_states.is_contiguous()
            and all(
                v is None or (k in ("use_cache", "output_attentions", "output_router_logits") and v is False)
                for k, v in kwargs.items()
            )
        ):
            # Only borrow an already-priced capture. The weak lease lasts through backward.
            joined = can_join_qwen35_residual(hidden_states, hidden_states, norm.weight)
            outputs = _rectangular_replay(self, hidden_states, joined, existing_only=True)
            if outputs is not None:
                residual, normalized = outputs
                mlp = self.mlp(normalized)
                return residual + (mlp[0] if isinstance(mlp, tuple) else mlp)
        if slot is not None and graphs:
            if not scope.is_recompute:
                slot["rectangular"] = (
                    self.block_type == "linear_attention"
                    and cache is None
                    and attention_mask is None
                    and _original(
                        hidden_states, input_budget=_trunk_input_budget("HALO_OPT_HF_LARGE_REPLAY")
                    )
                    and hidden_states.shape[1] > 1
                    and all(
                        v is None or (k in ("use_cache", "output_attentions", "output_router_logits") and v is False)
                        for k, v in kwargs.items()
                    )
                )
                if slot["rectangular"] and env_flag("HALO_OPT_HF_FAST_ADAM_HOSTGAP", True):
                    joined = can_join_qwen35_residual(hidden_states, hidden_states, norm.weight)
                    outputs = _rectangular_replay(self, hidden_states, joined, forward_only=True)
                    if outputs is not None:
                        slot["joined"] = joined
                        if env_flag("HALO_OPT_GDN_CUDA_GRAPH", True) and gdn_recompute_handoff_enabled():
                            scope.slot(self.linear_attn, "gdn_cuda_graph")
                        if isinstance(outputs, BorrowedResidual):
                            return outputs.add_mlp(self.mlp)
                        residual, normalized = outputs
                        mlp = self.mlp(normalized)
                        return residual + (mlp[0] if isinstance(mlp, tuple) else mlp)
            elif slot.get("rectangular") and torch.is_grad_enabled():
                outputs = _rectangular_replay(self, hidden_states, slot.get("joined", False))
                if outputs is None:
                    decoder_replay_graphs.stats["eager_rectangular"] += 1
                else:
                    if env_flag("HALO_OPT_GDN_CUDA_GRAPH", True) and gdn_recompute_handoff_enabled():
                        scope.slot(self.linear_attn, "gdn_cuda_graph")
                    residual, normalized = outputs
                    mlp = self.mlp(normalized)
                    return residual + (mlp[0] if isinstance(mlp, tuple) else mlp)
        replay = slot is not None and scope.is_recompute and slot.get("joined", False)
        eligible = (
            (replay or _original(hidden_states))
            and cache is None
            and self.block_type in ("linear_attention", "full_attention")
        )
        eps = _norm_epsilon(norm) if eligible else None
        if eps is None:
            return original(
                self,
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        x = self.input_layernorm(hidden_states)
        if self.block_type == "linear_attention":
            mixed = self.linear_attn(hidden_states=x, cache=None, attention_mask=attention_mask, **kwargs)
        else:
            mixed, _ = self.self_attn(
                hidden_states=x,
                position_embeddings=position_embeddings,
                cache=None,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )

        def residual_norm(a, b, weight):
            return qwen35_residual_norm(a, b, weight, eps)

        if slot is not None and can_join_qwen35_residual(hidden_states, mixed, norm.weight):
            # Both passes use the same rounded residual. Only the recompute builds the backward node.
            slot["joined"] = True
            outputs = _Qwen35ZeroCenteredRMSNormFn.apply(hidden_states, norm.weight, eps, mixed)
        elif replay:
            outputs = None
        else:
            outputs = _trunks.run(
                "residual",
                (eps, env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM", True), env_flag("HALO_OPT_HF_QUACK_RMS")),
                (hidden_states, mixed, norm.weight),
                residual_norm,
            )
        if outputs is None:
            residual = hidden_states + mixed
            normalized = norm(residual)
        else:
            residual, normalized = outputs
        mlp = self.mlp(normalized)
        return residual + (mlp[0] if isinstance(mlp, tuple) else mlp)

    return forward


def install_trunk_graphs(modeling):
    attention = modeling.Qwen3_5MoeAttention
    decoder = modeling.Qwen3_5MoeDecoderLayer
    if getattr(decoder, "_halo_trunk_graphs", False):
        return
    patch_layer_forward(attention, _attention_forward(modeling, attention.forward))
    patch_layer_forward(decoder, _decoder_forward(modeling, decoder.forward))
    decoder._halo_trunk_graphs = True
