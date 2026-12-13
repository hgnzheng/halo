"""Rank-uniform activation retention for full-weight Gemma text SFT on one EP8 node."""

import logging
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint
from transformers import TrainerCallback

from halo.distributed.expert_parallel.deepep.capacity import capacity_scope, training_token_bound
from halo.env import env_flag, env_str
from halo.kernels.gemma4_graph import GRAPH_BUDGET, DenseGraphPool
from halo.kernels.lowp.gemma4_expert_fp8 import static_expert_bytes
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.runtime.consensus import agree_across_ranks, rank_min
from halo.runtime.device_caps import memory_snapshot
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)
_GIB = 1 << 30
_LAYERS = 30
_WIDTH = 2816
_MAX_EXTRA = 2


@dataclass(frozen=True)
class ActivationPlan:
    retained: int
    projected_bytes: int
    expert_bytes: int
    uncached_layers: int = 0
    head_bytes: int = 0
    static_tokens: int = 0
    replay_delta: int = 0
    suffix_bytes: int = 0

    @property
    def replay_ep(self):
        """Whether all checkpointed layers reuse their original exchanges."""
        return self.uncached_layers == 0


def activation_plan(batch, length, available, *, fp8=False, static=False, graphs=True, cache_head=True):
    """Estimate live tensor bytes including the loss, optimizer, replay and one layer of backward scratch."""
    tokens = batch * length
    if batch < 1 or length < 1 or available <= 0:
        raise ValueError("Gemma activation planning requires positive batch, length and memory")
    # Persistent optimizer state, gathered parameters, reduce buffers and the chunked head.
    # The smallest observed peak was 31.6 GiB. The model assigns 3.2 GiB
    # to packed expert rows at that load and rounds the remaining base up.
    fixed = 29 * _GIB + tokens * (384 << 10) + 2 * tokens * length
    graph_supported = graphs and DenseGraphPool.supports_shape((batch, length, _WIDTH))
    if graph_supported:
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
        retain_max = (
            128 * 1024**2
            if env_flag("HALO_OPT_GEMMA4_RETAIN_FP32_PROBS", True) and length <= 8192
            else 64 * 1024**2 - 1
        )
        fixed += 5 * scores * (6 if scores <= retain_max else 2)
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
        # Cache the last exchanges first so backward releases their handles
        # before the first uncached layer dispatches again.
        layer_input = tokens * _WIDTH * 2
        baseline = fixed + _LAYERS * layer_input
        extra = replay - layer_input
        cached = max(0, limit - baseline) // extra
        return ActivationPlan(0, baseline + cached * extra, 0, uncached_layers=_LAYERS - cached, replay_delta=extra)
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
        # Reserve the bounded side-stream dense-MLP backward graph budget before spending
        # remaining bytes on load-skew headroom so the third graph slot fits at 4k tokens.
        branch_reserve = min(available // 64, _GIB) if graph_supported else 0
        skew_budget = max(0, limit - projected - branch_reserve)
        extra_rows = min(8 * tokens, skew_budget // (_LAYERS * row_bytes))
        expert += extra_rows * row_bytes
        projected += _LAYERS * extra_rows * row_bytes
    # Only the checkpoint input is guaranteed to disappear. The measured
    # peak need not include a full eight-destination dispatch at every layer.
    extra = saved - tokens * _WIDTH * 2 if keep < _LAYERS and not static_tokens else 0
    return ActivationPlan(
        keep, projected, expert, head_bytes=head_bytes, static_tokens=static_tokens, suffix_bytes=extra
    )


def _restore_attribute(owner, name, old):
    if old:
        setattr(owner, name, old[0])
    else:
        delattr(owner, name)


def _set_during(stack, owner, name, value):
    previous = (vars(owner)[name],) if name in vars(owner) else ()
    setattr(owner, name, value)
    stack.callback(_restore_attribute, owner, name, previous)


class _PartialReplay(TrainerCallback):
    """Admit optional replay buffers only after the first uncached optimizer step."""

    def __init__(self, layers, plan, replay, rebuild):
        self.layers = layers
        self.plan = plan
        self.replay = replay
        self.rebuild = rebuild
        self.cached = None

    def on_step_end(self, args, state, control, **kwargs):
        if self.cached == 0:
            return
        ceiling = memory_snapshot().ceiling
        spare = ceiling - ceiling // 32 - torch.cuda.max_memory_allocated()
        if self.cached is None:
            local = min(len(self.layers) - self.plan.uncached_layers, max(0, spare) // self.plan.replay_delta)
        else:
            local = self.cached if spare >= 0 else 0
        count = rank_min([local])[0]
        if count != self.cached:
            self.cached = count
            for index, layer in enumerate(self.layers):
                layer._gradient_checkpointing_func = self.rebuild if index < len(self.layers) - count else self.replay
            logger.info("Gemma cached exchanges in %d/%d checkpointed layers", count, len(self.layers))


class _SuffixRetention(TrainerCallback):
    """Price the next complete forward from a steady step with optimizer state already live."""

    def __init__(self, layers, plan, limit, shape, pool, counts):
        boundary = len(layers) - plan.retained
        self.layers = tuple(reversed(layers[max(0, boundary - _MAX_EXTRA) : boundary]))
        self.plan, self.limit, self.shape = plan, limit, shape
        self.pool, self.counts = pool, counts
        self.tokens = shape[0] * shape[1]
        self.extra = 0
        self.peak = None
        self.baseline = None
        self.armed = self.ready = False
        self.visits = self.rebuilds = self.discards = 0
        self.skew = self.step_skew = 0
        self.disabled = False

    def observe(self, assignments, rebuild, discard):
        # Reentrant checkpoints report once during backward. Promoted layers
        # report once in the original forward. No device count readback.
        self.visits += 1
        self.rebuilds += int(rebuild)
        self.discards += int(discard)
        excess = max(0, assignments - 8 * self.tokens)
        self.step_skew += excess * (4 * _WIDTH + 2 * 1408)
        self.skew = max(self.skew, self.step_skew)

    def on_step_begin(self, args, state, control, optimizer=None, **kwargs):
        self.initialized = bool(getattr(optimizer, "state", None))
        self.armed = True
        self.complete = False
        self.visits = self.rebuilds = self.discards = 0
        self.step_skew = 0
        self.heads = self.counts["supervised_head"]
        self.captures = self.pool.captures if self.pool else 0

    def before_forward(self, model, args, kwargs):
        """COLLECTIVE once before the first decoder layer, including ranks with a short batch."""
        if not self.armed:
            return
        self.armed = False
        ids = kwargs.get("input_ids", args[0] if args else None)
        self.complete = ids is not None and ids.shape == self.shape and model.training
        if not self.ready:
            return
        room = -1
        if self.initialized and self.complete and self.peak is not None and not self.disabled:
            memory = memory_snapshot()
            limit = min(self.limit, memory.ceiling)
            allocated, reserved = self.peak
            if self.extra:
                # The peak can move from backward to the head. Preserve the
                # original charge even when one promoted batch was cheaper.
                cost = self.extra * self.plan.suffix_bytes
                allocated = max(allocated, self.baseline[0] + cost)
                reserved = max(reserved, self.baseline[1] + cost)
            # The dense pool may own idle blocks. Charge its whole allowance,
            # including any slots a later backward could still capture.
            private = self.pool.byte_budget if self.pool else 0
            # The supervised loss caps the BF16 gradient stripe at 512 MiB.
            # Allow every token to become labeled, including compact hidden
            # rows, padding, FP32 gradients and per-vocabulary-tile statistics.
            head = (512 << 20) + (self.tokens + 7) * (64 << 10)
            room = (
                min(
                    limit - limit // 10 - max(allocated, torch.cuda.memory_allocated()) - memory.inactive - private,
                    limit - limit // 32 - max(reserved, memory.reserved),
                )
                - head
                - self.skew
            )
        spare = rank_min([room])[0]
        # A promoted peak already includes the extra suffix. Do not count
        # those bytes twice or keep adding layers on successive steps.
        if self.extra:
            count = self.extra if spare > 0 else 0
        else:
            count = min(len(self.layers), max(0, spare - 1) // self.plan.suffix_bytes)
        if count != self.extra:
            self.baseline = self.peak if count else None
            for index, layer in enumerate(self.layers):
                layer.gradient_checkpointing = index >= count
            self.extra = count
            if is_global_main_process():
                logger.info(
                    "Gemma retained layers=%d, extra=%d, minimum spare bytes=%d",
                    self.plan.retained + count,
                    count,
                    spare,
                )

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        stable = self.pool is None or self.pool.captures == self.captures
        measured = (
            self.complete
            and stable
            and self.visits == len(self.layers)
            and self.counts["supervised_head"] == self.heads + 1
        )
        if self.extra and (self.rebuilds or self.discards):
            self.disabled = True
            logger.info("Gemma suffix repacks=%d, down recomputations=%d", self.rebuilds, self.discards)
        self.peak = None
        if (
            self.ready
            and self.initialized
            and measured
            and getattr(optimizer, "state", None)
            and not (self.rebuilds or self.discards)
        ):
            self.peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        self.ready = True


@contextmanager
def decoder_retention(layers, plan, limit, *, trainer=None):
    """Checkpoint a prefix inside FSDP hooks. Backward frees the retained suffix before it replays the prefix."""
    inner = partial(checkpoint, use_reentrant=True)
    replay = scoped_checkpoint_func(inner)
    rebuild = scoped_checkpoint_func(inner, replay_ep=False)
    with ExitStack() as stack:
        uncached = plan.uncached_layers
        if trainer is not None and 0 < uncached < len(layers):
            callback = _PartialReplay(layers, plan, replay, rebuild)
            trainer.add_callback(callback)
            stack.callback(trainer.remove_callback, callback)
            uncached = len(layers)
        for index, layer in enumerate(layers):
            retain = index >= len(layers) - plan.retained
            if not retain:
                func = rebuild if index < uncached else replay
                _set_during(stack, layer, "_gradient_checkpointing_func", func)
            _set_during(stack, layer, "gradient_checkpointing", not retain)
            _set_during(stack, layer.experts, "_gemma_activation_budget", (plan.expert_bytes, limit))
            _set_during(stack, layer.experts, "_gemma_static_tokens", plan.static_tokens)
        yield


@contextmanager
def gemma_activation_budget(trainer):
    """COLLECTIVE at train entry and between steps. Each rank uses the minimum budget."""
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
    if not agree_across_ranks(plan):
        raise RuntimeError("Gemma activation plans differ across ranks")
    if is_global_main_process():
        logger.info(
            "Gemma EP8 %dx%d retains %d/%d decoder layers, projected %.2f GiB, allocator limit %.2f GiB, "
            "uncached exchanges in at least %d layers, head cache=%.2f GiB",
            length,
            batch,
            plan.retained,
            len(layers),
            plan.projected_bytes / _GIB,
            limit / _GIB,
            plan.uncached_layers,
            plan.head_bytes / _GIB,
        )
    torch.cuda.memory.set_per_process_memory_fraction(min(fraction, limit / total), device)
    try:
        with ExitStack() as stack:
            _set_during(stack, capacity_scope, "fixed_tokens", bound)
            stack.enter_context(decoder_retention(layers, plan, limit, trainer=trainer))
            _set_during(stack, model, "_gemma_head_budget", (plan.head_bytes, limit))
            pool = getattr(getattr(layers[0], "mlp", None), "_halo_graph_pool", None)
            if pool is not None:
                stack.callback(pool.drain)
                _set_during(stack, pool, "capture_ceiling", limit - limit // 16)
                # Preserve the same allocator reserve as activation_plan. Charge only
                # uncommitted bytes beyond the already budgeted dense pair.
                spare = max(0, limit - limit // 32 - plan.projected_bytes)
                prepaid = GRAPH_BUDGET if pool.supports_shape((batch, length, _WIDTH)) else 0
                bonus = min(spare, limit // 64) if plan.retained else 0
                # Enable the third (residual backward) graph slot only when bonus covers its
                # 3x input-size charge; otherwise it steals slot 2 and starves _mlp_backward.
                branch_need = 18 * batch * length * _WIDTH
                _set_during(stack, pool, "byte_budget", prepaid + bonus)
                _set_during(stack, pool, "branch_backward", bonus >= branch_need)
            adaptive = plan.replay_ep and plan.suffix_bytes > 0 and bound == batch * length
            counts = Counter() if is_global_main_process() or adaptive else None
            if counts is not None:
                _set_during(stack, model, "_gemma_counts", counts)
            if is_global_main_process():
                for layer in layers:
                    _set_during(stack, layer.experts, "_gemma_counts", counts)
                if pool is not None:
                    _set_during(stack, pool, "counts", counts)
            if adaptive:
                callback = _SuffixRetention(layers, plan, limit, (batch, length), pool, counts)
                for layer in callback.layers:
                    _set_during(stack, layer.experts, "_gemma_suffix_probe", callback.observe)
                stack.callback(model.register_forward_pre_hook(callback.before_forward, with_kwargs=True).remove)
                trainer.add_callback(callback)
                stack.callback(trainer.remove_callback, callback)
            yield
            if is_global_main_process():
                logger.info("Gemma rank 0 executions %s", dict(counts))
                if pool is not None:
                    logger.info("Gemma shared MLP graphs: %d captures, %d replays", pool.captures, pool.replays)
    finally:
        torch.cuda.memory.set_per_process_memory_fraction(fraction, device)
