"""Install and validate Mini full-loop replay after the adapters and checkpoint policy are in place."""

import atexit
import gc
import logging
import time
from contextlib import nullcontext
from functools import wraps

import torch

from halo.hardware import physical_budget
from halo.kernels import inkling_mini
from halo.kernels.inkling_dense import prepare_projections, prepare_qkv
from halo.kernels.inkling_loop_lora import loop_candidates
from halo.kernels.inkling_memory import checkpoint_message_outputs
from halo.kernels.inkling_projection_cache import ProjectionCacheError
from halo.kernels.inkling_retention import (
    capture_plans,
    head_reserve,
    is_capture_unavailable,
    tape_budget,
    uses_chunked_loss,
)
from halo.kernels.inkling_triton_kernels_v5 import (
    FullLoopGraph,
    ReplayParityError,
    _FusionScope,
    capture_with_backoff,
)
from halo.kernels.inkling_visits import _VISITS, supports_bf16_regions, visit_budget, visit_plan
from halo.models.families.inkling2 import crossing_taps
from halo.models.families.inkling2_banks import cached_block_trunk, message_pass
from halo.models.families.inkling2_bindings import ReplayBindings
from halo.models.families.inkling2_gate import install_w6_rmsnorm
from halo.models.families.inkling2_messages import message_cache
from halo.models.families.inkling2_trunk import install_lora_epilogue
from halo.models.families.inkling2_w7 import install_clip, install_output_gate

logger = logging.getLogger(__name__)


def _layout_matches(mask, cached_mask, pos, cached_pos, *, defer=False):
    # Both descriptors must match. Resolve the reductions with a single
    # scalar read so a changed document boundary can still run eagerly.
    match = None
    for actual, cached in ((mask, cached_mask), (pos, cached_pos if pos is not None else None)):
        if actual is cached:
            continue
        if (
            actual is None
            or cached is None
            or (actual.device, actual.dtype, actual.shape) != (cached.device, cached.dtype, cached.shape)
        ):
            return False
        same = (actual == cached).all()
        match = same if match is None else match & same
    return match is None or (match if defer else bool(match))


def install_full_loop(backbone):
    """Install after PEFT and scoped GC. Specialize one mask layout; other layouts run eagerly."""
    from transformers.models.inkling2_loop import (  # noqa: PLC0415 - load only for Mini training
        modeling_inkling2_loop as upstream,
    )

    config = backbone.config
    if (len(backbone.layers), config.loop_layer_index_start, config.loop_layer_index_end, config.loop_num_passes) != (
        24,
        6,
        18,
        3,
    ) or (not inkling_mini.options.w8_gc and not all(layer.gradient_checkpointing for layer in backbone.layers)):
        raise ValueError("Wave 5 requires full decoder checkpointing and the fixed Mini loop")
    if any(isinstance(m, torch.nn.Dropout) and m.p for m in backbone.modules()):
        raise ValueError("Wave 5 requires dropout-free Mini training")
    if config._attn_implementation != "inkling2_relative_flex":
        raise ValueError("Wave 5 requires Inkling relative FlexAttention")
    for layer in backbone.layers:
        if not getattr(layer.mlp, "_use_grouped_mm", False) or layer.mlp.ep_size != 1:
            raise ValueError("Wave 5 requires single-rank grouped experts")
        if getattr(layer.mlp, "balancing_biases", None) is not None or layer.mlp._capture_routing:
            raise ValueError("Wave 5 requires stateless routing")
        for name in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            install_lora_epilogue(getattr(layer.self_attn, name).linear)

    adapters = tuple(m for m in backbone.modules() if hasattr(m, "lora_A") and hasattr(m, "active_adapters"))
    opts = inkling_mini.options
    epilogues = list(adapters) if opts.fuse_lora else []
    if ((opts.fuse_swiglu or opts.expert_epilogue) and opts.swiglu) or opts.w7_route_sort or opts.w7_router:
        epilogues.extend(layer.mlp for layer in backbone.layers)
    if opts.direct_dx and opts.fp8_moe:
        epilogues.extend(layer.mlp for layer in backbone.layers)
    if opts.batch_msg_read > 1:
        epilogues.extend(m for m in backbone.modules() if isinstance(m, upstream.Inkling2LoopMessageAttentionResidual))
    # Scope each optimization to the candidate and its captured checkpoint recomputations.

    # A log-scaled clip owns two child modules. Keep their eager implementations
    # intact for fallback and fuse the entire operation at the parent boundary.
    inner_clips = {m.l2_clip for m in backbone.modules() if type(m).__name__ == "Inkling2LoopLogScaledL2Clip"}
    for module in backbone.modules():
        name = type(module).__name__
        if (
            opts.w7_clip
            and module not in inner_clips
            and name in ("Inkling2LoopL2Clip", "Inkling2LoopScaledL2Clip", "Inkling2LoopLogScaledL2Clip")
            and "forward" not in vars(module)
        ):
            install_clip(module)
            epilogues.append(module)
        elif opts.w7_output_gate and name == "Inkling2LoopGatedOutputProjection" and "forward" not in vars(module):
            install_output_gate(module)
            epilogues.append(module)
        elif opts.w6_rmsnorm and name in ("Inkling2LoopRMSNorm", "Inkling2LoopUnweightedRMSNorm"):
            install_w6_rmsnorm(module)
            epilogues.append(module)
        elif (
            (opts.w6_block and name == "Inkling2LoopBlockAttentionResidual")
            or (opts.w6_message and name == "Inkling2LoopMessageAttentionResidual")
            or (opts.w6_gate and name == "Inkling2LoopMessageGate")
            or (opts.w7_dynamic_conv and name == "Inkling2LoopDynamicShortConvolution")
            or (opts.w6_conv and name == "Inkling2LoopShortConvolution")
            or (opts.w6_attention and name in ("Inkling2LoopFullAttention", "Inkling2LoopSlidingAttention"))
        ):
            epilogues.append(module)
    epilogues = tuple(dict.fromkeys(epilogues))
    if opts.quack_norm:
        for layer in backbone.layers:
            for name in ("input_layernorm", "q_input_layernorm", "k_input_layernorm", "v_input_layernorm"):
                norm = getattr(layer, name, None)
                if norm is not None:
                    norm._inkling_quack_target = True
        if hasattr(backbone, "norm"):
            backbone.norm._inkling_quack_target = True
    if opts.dense_fp8:
        logger.info("Mini packed %d physical dense matrices or gate pairs", prepare_projections(backbone.layers))
    fusion_scope = _FusionScope(epilogues, adapters if opts.fuse_lora else ()) if epilogues else None
    forward = backbone.forward
    graph = None
    static_pos = static_mask = layout_key = None
    warmups = training_calls = last_replay_call = 0
    warmup_peak = 0
    warmup_layout = None

    def observe_warmup_gradient(grad):
        # The trainer resets its allocator peak at each step begin. Read it as
        # the eager trunk finishes backward, before the next reset.
        nonlocal warmup_peak
        warmup_peak = max(warmup_peak, torch.cuda.max_memory_allocated(grad.device))

    # Trainer requests train(True) every step. Recurse on actual mode or
    # topology changes, and whenever a descendant implements its own train().
    train = backbone.train

    @wraps(train)
    def set_training(mode=True):
        if mode is True and graph is not None and graph.bindings.already_training():
            return backbone
        return train(mode)

    if "train" not in vars(backbone):
        backbone.train = set_training
    output_type = upstream.MoeModelOutputWithPast

    def build_masks(x, positions, padding):
        options = {
            "config": config,
            "inputs_embeds": x.detach(),
            "attention_mask": padding,
            "position_ids": positions,
            "cache": None,
        }
        return {
            "full_attention": upstream.create_causal_mask(**options),
            "sliding_attention": upstream.create_sliding_window_causal_mask(**options),
            "linear_attention": upstream.create_recurrent_attention_mask(**options),
        }

    def compact_forward(x, positions, masks):
        fused = opts.w6_cache and getattr(backbone.final_input, "_inkling_wave5_fused", False)
        return cached_block_trunk(
            backbone,
            x,
            masks,
            positions,
            upstream.get_relative_distance,
            cache_values=False,
            cache_inverse=fused,
            checkpoint_messages=True,
        )

    disabled = False

    @wraps(forward)
    def wrapped(*args, **kwargs):
        nonlocal graph, static_pos, static_mask, layout_key, warmups
        nonlocal training_calls, last_replay_call, disabled, warmup_peak, warmup_layout
        training_calls += int(backbone.training and torch.is_grad_enabled())
        x = kwargs.get("inputs_embeds")
        pos, mask = kwargs.get("position_ids"), kwargs.get("attention_mask")
        flags = {
            k: v
            for k, v in kwargs.items()
            if k not in ("inputs_embeds", "position_ids", "attention_mask", "return_dict")
        }
        eligible = (
            not args
            and backbone.training
            and torch.is_grad_enabled()
            and isinstance(x, torch.Tensor)
            and (kwargs.get("use_cache") is False or not config.use_cache)
            and not any(
                getattr(config, name, False)
                for name in ("output_attentions", "output_hidden_states", "output_router_logits")
            )
            and x.is_cuda
            and x.ndim == 3
            and (x.shape[0] == 1 or (opts.wave6 and x.shape[0] >= 1))
            and x.numel()
            and kwargs.get("return_dict") is not False
            and all(
                k
                in {
                    "cache",
                    "use_cache",
                    "input_ids",
                    "output_hidden_states",
                    "output_attentions",
                    "output_router_logits",
                }
                and (v is None or v is False)
                for k, v in flags.items()
            )
            and (pos is None or isinstance(pos, torch.Tensor) and pos.shape in ((1, x.shape[1]), x.shape[:2]))
            and (mask is None or isinstance(mask, torch.Tensor) and mask.shape == x.shape[:2])
            and all(layer.training and (opts.w8_gc or layer.gradient_checkpointing) for layer in backbone.layers)
        )
        compact = (
            eligible
            and checkpoint_message_outputs(x, config, opts.allocator_limit)
            and all(layer.gradient_checkpointing for layer in backbone.layers)
        )

        def eager():
            if not compact:
                return forward(*args, **kwargs)
            positions = torch.arange(x.size(1), device=x.device)[None] if pos is None else pos
            hidden = compact_forward(x, positions, build_masks(x, positions, mask))
            return output_type(last_hidden_state=hidden)

        def bypass(reason):
            nonlocal disabled
            graph.bypasses += 1
            logger.info("Mini loop replay bypass (%s), captured shape=%s", reason, layout_key[0])
            if opts.allocator_limit and not graph.pending:
                # A second eager forward cannot reuse the captured private pool.
                disabled = True
                backbone._inkling_release_fp8_graph()
                torch.cuda.empty_cache()
            return eager()

        if not eligible or disabled:
            return bypass("ineligible call") if graph is not None else eager()
        # Position/mask values determine the sparse FlexAttention block lists and
        # convolution document boundaries. Never replay stale descriptors on a new layout.
        input_layout = (
            x.shape,
            x.device,
            x.dtype,
            x.requires_grad,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            pos is None,
            uses_chunked_loss(),
        )
        if graph is None:
            if input_layout != warmup_layout:
                warmup_layout, warmups, warmup_peak = input_layout, 0, 0
            if warmups < 2:
                if opts.w8_gc and x.requires_grad:
                    x.register_hook(observe_warmup_gradient)
                warmups += 1
                return eager()
        if graph is not None:
            guard_start = time.perf_counter()
            if graph.pending or input_layout != layout_key or torch.cuda.current_stream(x.device) != graph.stream:
                return bypass("shape, stream or pending backward")
            mask_ok = _layout_matches(mask, static_mask, pos, static_pos, defer=True)
            start = time.perf_counter()
            valid = graph.bindings.matches()
            graph.last_bindings_ms = (time.perf_counter() - start) * 1000
            if not valid or not mask_ok:
                return bypass("bindings" if not valid else "document layout")
            graph.last_guard_ms = (time.perf_counter() - guard_start) * 1000
        else:
            tokens = x.shape[0] * x.shape[1]
            head_bytes = head_reserve(tokens, config.unpadded_vocab_size, uses_chunked_loss(), opts.static_head)
            params = [p for p in backbone.parameters() if p.requires_grad]
            copies = 2 * (x.nbytes + sum(p.nbytes for p in params))
            budget = max(0, tape_budget(x.device, warmup_peak, head_bytes) - copies)
            logger.info(
                "Mini batch=%d length=%d warmup_peak=%d head_reserve=%d chunked=%s tape_budget=%d",
                *x.shape[:2],
                warmup_peak,
                head_bytes,
                uses_chunked_loss(),
                budget,
            )
            # The graph pool and packed projections are optional. Preserve
            # checkpointed training at shapes already near the allocator cap.
            if not budget:
                logger.warning("Mini has no graph headroom at %d tokens. Keeping eager checkpoints", tokens)
                disabled = True
                return eager()
            before = torch.cuda.memory_allocated(x.device)
            if opts.dense_fp8:
                # Also validate after any load or parameter swap between installation and capture.
                prepare_projections(backbone.layers)
            elif opts.fuse_lora and opts.w7_lora_split:
                try:
                    logger.info("Mini packed BF16 QKV on %d physical layers", prepare_qkv(backbone.layers, budget))
                except torch.OutOfMemoryError:
                    for layer in backbone.layers:
                        layer.self_attn._inkling_qkv = None
                    logger.warning("No space for optional BF16 projection packs. Keeping eager checkpoints")
                    disabled = True
                    return eager()
            static_mask = None if mask is None else mask.detach().clone()
            static_pos = torch.arange(x.shape[1], device=x.device)[None] if pos is None else pos.detach().clone()
            for kernel_size in {layer.post_attention_convolution.conv_kernel_size for layer in backbone.layers}:
                crossing_taps(static_pos, kernel_size)
            masks = build_masks(x, static_pos, static_mask)

            def body(embeddings):
                if compact:
                    return compact_forward(embeddings, static_pos, masks)
                # The bank cache follows the same document layout as the eager trunk.
                if opts.w6_cache and getattr(backbone.final_input, "_inkling_wave5_fused", False):
                    with message_pass(), message_cache() if opts.message_cache else nullcontext():
                        return cached_block_trunk(
                            backbone,
                            embeddings,
                            masks,
                            static_pos,
                            upstream.get_relative_distance,
                            cache_values=opts.w6_values,
                        )
                if opts.w6_batch and getattr(backbone.message_input, "_inkling_wave5_fused", False):
                    with message_pass():
                        return original_body(embeddings)
                return original_body(embeddings)

            def original_body(embeddings):
                return forward(
                    inputs_embeds=embeddings,
                    use_cache=False,
                    position_ids=static_pos,
                    attention_mask=masks,
                    return_dict=True,
                ).last_hidden_state

            # Packs and static mask tensors persist alongside the entire measured peak.
            growth = max(0, torch.cuda.memory_allocated(x.device) - before)
            budget = max(0, min(budget - growth, tape_budget(x.device, warmup_peak + growth, head_bytes) - copies))
            retain = visit_budget(opts.w8_gc, tokens, budget, opts.w9_policy)
            dense = not opts.fp8_moe and supports_bf16_regions(backbone.layers)
            adaptive = (
                (dense or (opts.fp8_moe_mode == "full" and opts.fp8_projections == "both"))
                and opts.w9_policy == "visits"
                and all(layer.gradient_checkpointing for layer in backbone.layers)
            )

            def build_graph(retain, selective, cache_dx, tapes=None, cache_bytes=None, select_tapes=None):
                allocated = torch.cuda.memory_allocated(x.device)
                candidate = FullLoopGraph(
                    body,
                    x,
                    params,
                    backbone.layers,
                    fusion_scope=fusion_scope,
                    retain=retain,
                    selective=selective,
                    cache_dx=cache_dx,
                    tapes=tapes,
                    cache_bytes=cache_bytes,
                    select_tapes=select_tapes,
                )
                delta = torch.cuda.memory_allocated(x.device) - allocated
                logger.info(
                    "Inkling capture built forward_visits=%d recomputed_visits=%d expert_regions=%d live_delta_bytes=%d",
                    *candidate.visit_counts,
                    candidate.selective_visits,
                    delta,
                )
                # Even a fully checkpointed capture owns a private pool. Check
                # the space available to the real head after reclaiming idle blocks.
                torch.cuda.empty_cache()
                free, total = torch.cuda.mem_get_info(x.device)
                limit = int(total * torch.cuda.get_per_process_memory_fraction(x.device))
                available = min(physical_budget(free, total), limit - torch.cuda.memory_reserved(x.device))
                # Replay clones the output and copies gradients out of the private pool.
                if available < head_bytes + x.nbytes + sum(buf.nbytes for buf in candidate.packed):
                    raise torch.OutOfMemoryError("insufficient headroom for the vocabulary projection")
                return candidate

            if not budget:
                logger.warning("Mini static allocations exhausted the graph budget. Keeping eager checkpoints")
            elif adaptive and opts.measured_tapes and opts.w8_gc:
                allowed = visit_plan(backbone.layers, opts.w8_gc)
                mlp = backbone.layers[0].mlp
                pair = getattr(mlp, "_halo_fp8_experts", None)
                gate, down = (mlp.gate_up_proj, mlp.down_proj) if dense else (pair.gate.weight, pair.down.weight)
                routed = tokens * mlp.top_k
                gate_bytes = routed * gate.size(-1) * 2
                down_bytes = routed * down.size(-1) * 2
                plans = None
                selected_plan = None

                def first_plan(costs):
                    nonlocal plans, selected_plan
                    if set(costs) != set(range(len(_VISITS))) or any(
                        not {"full", "region", "gate", "down"} <= row.keys() for row in costs.values()
                    ):
                        raise ProjectionCacheError("incomplete admitted visit measurements")
                    plans = capture_plans(
                        costs,
                        allowed,
                        budget,
                        gate_bytes,
                        down_bytes,
                        hybrid=opts.hybrid_tapes,
                        cache_enabled=not dense and opts.budget_dx and getattr(pair.gate, "scratch", None) is not None,
                        recurrent_bytes=0 if dense else 12 * (gate.nbytes + down.nbytes),
                    )
                    logger.info(
                        "Mini tokens=%d capture budget=%d estimated full bytes=%d full-attention visit ms=%.3f",
                        tokens,
                        budget,
                        sum(costs[v]["full"].live for v in allowed),
                        sum(
                            costs[v]["full"].ms
                            for v, layer in enumerate(_VISITS)
                            if getattr(backbone.layers[layer], "attention_type", None) == "full_attention"
                        ),
                    )
                    selected_plan = next(plans)
                    if (
                        dense
                        and opts.loop_gradients
                        and not opts.w6_close
                        and fusion_scope is not None
                        and len(selected_plan[0]) == len(_VISITS)
                        and all(mode == "full" for mode in selected_plan[0].values())
                    ):
                        spare = budget - sum(costs[v]["full"].live for v in allowed)
                        fusion_scope.loop_gradients = loop_candidates(backbone.layers, tokens, spare)
                    return selected_plan

                retry = False
                while True:
                    try:
                        if plans is None:
                            graph = build_graph(0, 0, False, select_tapes=first_plan)
                        else:
                            if not retry:
                                selected_plan = next(plans, None)
                            retry = False
                            if selected_plan is None:
                                break
                            tapes, spare = selected_plan
                            graph = build_graph(0, 0, spare > 0, tapes, spare)
                    except (torch.OutOfMemoryError, ProjectionCacheError, ReplayParityError) as exc:
                        logger.warning("Inkling capture rejected plan=%s: %s", selected_plan, exc)
                    except RuntimeError as exc:
                        if not is_capture_unavailable(exc):
                            raise
                        logger.warning("Inkling Wave 13 stream capture unavailable: %s", exc)
                        break
                    else:
                        uncached = sum(
                            w.data_ptr() not in graph.cached_dx for seq in graph.transpose_plans.values() for w in seq
                        )
                        logger.info(
                            "Inkling tapes=%s replay_transposes=%d cached_dx_bytes=%d",
                            graph.tapes,
                            uncached,
                            sum(t.nbytes for t in graph.cached_dx.values()),
                        )
                        break
                    if fusion_scope is not None and fusion_scope.loop_gradients:
                        fusion_scope.loop_gradients = ()
                        retry = True
                    gc.collect()
                    torch.cuda.empty_cache()
                    if plans is None:
                        # Admission failed before a measured plan could be constructed.
                        graph = capture_with_backoff(
                            retain,
                            build_graph,
                            allow_selective=True,
                        )
                        break
            else:
                graph = capture_with_backoff(
                    retain,
                    build_graph,
                    allow_selective=adaptive,
                )
            if graph is None:
                # Restore eager memory use before starting the real forward.
                for layer in backbone.layers:
                    if hasattr(layer.self_attn, "_inkling_qkv"):
                        layer.self_attn._inkling_qkv = None
                static_mask = static_pos = masks = None
                gc.collect()
                torch.cuda.empty_cache()
                disabled = True
                return eager()
            logger.info(
                "Wave 5 captured %s decoder visits; fused epilogues=%s", graph.visit_counts, graph.uses_fusions
            )
            logger.info("Inkling Wave 9 expert checkpoint visits=%d", graph.expert_visits)
            logger.info(
                "Inkling Wave 12 expert_regions=%d cached_dx_banks=%d cached_dx_bytes=%d",
                graph.selective_visits,
                len(graph.cached_dx),
                sum(t.nbytes for t in graph.cached_dx.values()),
            )
            if opts.wave6 or opts.w6_attention or opts.fp8_moe:
                logger.info("Wave 6 captured operator calls %s", graph.dispatch_counts)

            def report_replays():
                logger.info(
                    "Inkling loop replays=%d bypasses=%d last_replay_call=%d training_calls=%d",
                    graph.replays,
                    graph.bypasses,
                    last_replay_call,
                    training_calls,
                )

            def release_graph():
                nonlocal graph, warmups, warmup_peak, static_mask, static_pos, layout_key
                # Drop the graph-private activation pool before returning BF16 masters to the GPU.
                report_replays()
                atexit.unregister(report_replays)
                for layer in backbone.layers:
                    if hasattr(layer.self_attn, "_inkling_qkv"):
                        layer.self_attn._inkling_qkv = None
                del backbone._inkling_loop_graph
                del backbone._inkling_release_fp8_graph
                graph = None
                warmups = warmup_peak = 0
                static_mask = static_pos = layout_key = None
                gc.collect()

            backbone._inkling_release_fp8_graph = release_graph
            atexit.register(report_replays)
            backbone._inkling_loop_graph = graph
            graph.bindings = ReplayBindings(backbone, adapters)
            graph.frozen = graph.bindings.frozen
            graph.static_tensors = (static_pos, masks, static_mask)
            layout_key = input_layout
        if opts.allocator_limit and any(p.grad is not None for p in graph.params):
            return bypass("existing gradients")
        before = graph.replays
        hidden = graph(x)
        if graph.replays > before:
            last_replay_call = training_calls
        return output_type(last_hidden_state=hidden)

    backbone.forward = wrapped
