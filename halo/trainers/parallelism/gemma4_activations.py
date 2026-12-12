"""Rank-uniform activation retention for full-weight Gemma text SFT on one EP8 node."""

import logging
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, training_token_bound
from halo.env import env_flag, env_str
from halo.kernels.gemma4_graph import GRAPH_BUDGET, DenseGraphPool
from halo.kernels.lowp.gemma4_expert_fp8 import static_expert_bytes
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.runtime.consensus import rank_min
from halo.runtime.device_caps import memory_snapshot
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)
_GIB = 1 << 30
_LAYERS = 30
_WIDTH = 2816


@dataclass(frozen=True)
class ActivationPlan:
    retained: int
    projected_bytes: int
    expert_bytes: int
    replay_ep: bool = True
    head_bytes: int = 0
    static_tokens: int = 0


def activation_plan(batch, length, available, *, fp8=False, static=False, graphs=True, cache_head=True):
    """Estimate live tensor bytes including the loss, optimizer, replay and one layer of backward scratch."""
    tokens = batch * length
    if batch < 1 or length < 1 or available <= 0:
        raise ValueError("Gemma activation planning requires positive batch, length and memory")
    # Persistent optimizer state, gathered parameters, reduce buffers and the chunked head.
    # The smallest observed peak was 31.6 GiB. The model assigns 3.2 GiB
    # to packed expert rows at that load and rounds the remaining base up.
    fixed = 29 * _GIB + tokens * (384 << 10) + 2 * tokens * length
    if graphs and DenseGraphPool.supports_shape((batch, length, _WIDTH)):
        fixed += GRAPH_BUDGET
    # One cached dispatch per layer. A source token visits a destination rank at most once.
    wire = _WIDTH + 4 * (_WIDTH // 128) if fp8 else 2 * _WIDTH
    replay = tokens * (8 * wire + 4 * _WIDTH + 2048)
    # Prefer a full decoder at the mean BF16 load. Under skew the expert
    # block can drop its down projection without redoing the whole layer.
    row_bytes = wire + 2 * (1408 + _WIDTH)
    expert = tokens * 8 * row_bytes
    # BF16 stores packed gate/up, regenerating the activation during dX.
    saved = tokens * (96 << 10) + expert
    # Small matmuls also save FP32 probabilities. Larger matrices use variable-length attention.
    scores = 16 * tokens * length
    if scores * 2 <= _GIB:
        fixed += 5 * scores * (6 if scores < 64 * 1024**2 else 2)
    limit = available - available // 32
    # Reserve one layer of padded scratch only when the baseline exchange still fits.
    padded = static_expert_bytes(tokens) if static and fp8 else 0
    static_tokens = 0
    if padded and padded <= min(available // 16, limit - fixed - 3 * _GIB - _LAYERS * replay):
        fixed += padded
        static_tokens = tokens
    # Reentrant recomputation and native FP8 need additional working space.
    if fp8 or fixed + _LAYERS * saved > limit:
        fixed += 3 * _GIB
        expert = (tokens * 10 + (16 * 128 if fp8 else 0)) * row_bytes
        saved = tokens * (120 << 10) + expert
    minimum = fixed + _LAYERS * replay
    if minimum > limit:
        # Keep only the BF16 checkpoint inputs. All ranks rebuild the exchange
        # on backward. The allocator decides whether this smaller plan fits.
        inputs = tokens * _WIDTH * 2 * _LAYERS
        return ActivationPlan(0, fixed + inputs, 0, replay_ep=False)
    keep = min(_LAYERS, (limit - minimum) // (saved - replay))
    projected = minimum + keep * (saved - replay)
    head_bytes = 0
    if not fp8 and keep == _LAYERS:
        # Cache the rounded softcap operand only if all targets fit. The loss
        # checks actual allocator pressure again after the last decoder layer.
        head = tokens * 262144 * 2
        if cache_head and head <= min(available // 16, limit - projected):
            head_bytes = head
            projected += head
        extra_rows = min(8 * tokens, (limit - projected) // (_LAYERS * row_bytes))
        expert += extra_rows * row_bytes
        projected += _LAYERS * extra_rows * row_bytes
    return ActivationPlan(keep, projected, expert, head_bytes=head_bytes, static_tokens=static_tokens)


def _restore_attribute(owner, name, old):
    if old:
        setattr(owner, name, old[0])
    else:
        delattr(owner, name)


def _set_during(stack, owner, name, value):
    previous = (vars(owner)[name],) if name in vars(owner) else ()
    setattr(owner, name, value)
    stack.callback(_restore_attribute, owner, name, previous)


@contextmanager
def decoder_retention(layers, plan, limit):
    """Checkpoint a prefix inside FSDP hooks. Backward frees the retained suffix before it replays the prefix."""
    replay = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True), replay_ep=plan.replay_ep)
    with ExitStack() as stack:
        for index, layer in enumerate(layers):
            retain = index >= len(layers) - plan.retained
            if not retain:
                _set_during(stack, layer, "_gradient_checkpointing_func", replay)
            _set_during(stack, layer, "gradient_checkpointing", not retain)
            _set_during(stack, layer.experts, "_gemma_activation_budget", (plan.expert_bytes, limit))
            _set_during(stack, layer.experts, "_gemma_static_tokens", plan.static_tokens)
        yield


@contextmanager
def gemma_activation_budget(trainer):
    """COLLECTIVE at train entry only. Every rank uses the smallest available allocator budget."""
    model = trainer.model
    ep = getattr(trainer, "_ep_config", None)
    if not (
        getattr(model, "_halo_gemma4_flce_patched", False)
        and env_flag("HALO_OPT_GEMMA4_SAC", True)
        and ep is not None
        and ep.ep_size == ep.stage_world_size == get_global_world_size() == 8
        and ep.expert_tp_size == 1
        and ep.node_local
        and ep.use_grouped_gemm
        and not ep.fp32_experts
        and trainer._fsdp_wrapped
        and trainer.args.max_length
        and trainer.args.gradient_accumulation_steps == 1
        and torch.cuda.is_available()
    ):
        yield
        return
    cfg = model.config.get_text_config()
    layers = decoder_layers(backbone_with_layers(model))
    if (
        layers is None
        or len(layers) != _LAYERS
        or cfg.hidden_size != _WIDTH
        or cfg.num_kv_shared_layers
        or cfg.hidden_size_per_layer_input
        or cfg.top_k_experts != 8
        or cfg.num_experts != 128
        or cfg.moe_intermediate_size != 704
        or not all(hasattr(layer, "experts") and layer.experts.gate_up_proj.requires_grad for layer in layers)
    ):
        yield
        return
    device = torch.cuda.current_device()
    memory = memory_snapshot()
    fraction, total, available = memory.fraction, memory.total, memory.ceiling
    batch, length = trainer.args.per_device_train_batch_size, trainer.args.max_length
    limit, batch_min, length_min, neg_b, neg_s, bound = rank_min(
        [available, batch, length, -batch, -length, training_token_bound(trainer.args)]
    )
    if (batch_min, length_min) != (-neg_b, -neg_s):
        raise ValueError("Gemma SFT requires the same batch and sequence limits on every rank")
    if limit <= 0:
        logger.warning("No allocator headroom for optional Gemma retention")
        yield
        return
    plan = activation_plan(
        batch,
        length,
        limit,
        fp8=getattr(getattr(layers[0].experts, "dispatcher", None), "hopper_ep", False)
        and env_flag("HALO_OPT_GEMMA4_EXPERT_FP8", env_flag("HALO_GEMMA4_FP8"))
        and env_str("HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND", "deepgemm") == "deepgemm",
        static=env_flag("HALO_OPT_GEMMA4_STATIC_EP"),
        graphs=env_flag("HALO_OPT_GEMMA4_GRAPH", True),
        cache_head=env_flag("HALO_OPT_GEMMA4_CACHE_HEAD", True) and env_flag("HALO_OPT_GEMMA4_TILED_CE", True),
    )
    if is_global_main_process():
        logger.info(
            "Gemma EP8 %dx%d retains %d/%d decoder layers, projected %.2f GiB, allocator limit %.2f GiB, "
            "expert replay=%s, head cache=%.2f GiB",
            length,
            batch,
            plan.retained,
            len(layers),
            plan.projected_bytes / _GIB,
            limit / _GIB,
            plan.replay_ep,
            plan.head_bytes / _GIB,
        )
    torch.cuda.memory.set_per_process_memory_fraction(min(fraction, limit / total), device)
    try:
        with ExitStack() as stack:
            _set_during(stack, capacity_scope, "fixed_tokens", bound)
            stack.enter_context(decoder_retention(layers, plan, limit))
            _set_during(stack, model, "_gemma_head_budget", (plan.head_bytes, limit))
            pool = getattr(getattr(layers[0], "mlp", None), "_halo_graph_pool", None)
            if pool is not None:
                _set_during(stack, pool, "capture_ceiling", limit - limit // 16)
                # Preserve the same allocator reserve as activation_plan. Charge only
                # uncommitted bytes beyond the already budgeted dense pair.
                spare = max(0, limit - limit // 32 - plan.projected_bytes)
                prepaid = GRAPH_BUDGET if pool.supports_shape((batch, length, _WIDTH)) else 0
                bonus = min(spare, limit // 64) if plan.retained else 0
                _set_during(stack, pool, "byte_budget", prepaid + bonus)
                _set_during(stack, pool, "branch_backward", bool(bonus))
            counts = Counter() if is_global_main_process() else None
            if counts is not None:
                _set_during(stack, model, "_gemma_counts", counts)
                for layer in layers:
                    _set_during(stack, layer.experts, "_gemma_counts", counts)
                if pool is not None:
                    _set_during(stack, pool, "counts", counts)
            yield
            if counts is not None:
                logger.info("Gemma rank 0 executions %s", dict(counts))
                if pool is not None:
                    logger.info("Gemma shared MLP graphs: %d captures, %d replays", pool.captures, pool.replays)
    finally:
        torch.cuda.memory.set_per_process_memory_fraction(fraction, device)
