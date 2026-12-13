"""Allocate post-Adam activation headroom across all Nemotron decoder blocks."""

import functools
import logging
import math
import os
from collections import Counter
from contextlib import nullcontext

import pyarrow.compute as pc
import torch
from transformers import TrainerCallback

from halo.data.sources.token_mix import TokenMix
from halo.distributed.expert_parallel.deepep.capacity import padded_wire_hidden
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.env import env_flag, env_str, nemotron_fp8_enabled, nemotron_ssd_precision
from halo.kernels.cuda_nvrtc.admission import warm_nemotron
from halo.kernels.ep8_fp8 import clear_weight_cache
from halo.kernels.nemotron_graph import (
    CHUNK,
    BlockGraph,
    clear_graphs,
    graph_charge,
    profile_events,
    small_shape,
    training_shape,
)
from halo.kernels.nemotron_latency import MIN_QUEUE_DEPTH, TRANSPORT_BYTES
from halo.kernels.nemotron_mamba import warm_mamba
from halo.kernels.nemotron_ssd import warm_state_pass
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.mem_budget_planner import choose_modes, hybrid_modes
from halo.models.nemotron_sac import (
    STATE_ONLY,
    AttentionTimer,
    fits_activation_budget,
    install_attention,
    install_norm,
    install_projection,
    operator_checkpoint,
)
from halo.runtime.consensus import agree_across_ranks, rank_max, rank_min
from halo.runtime.device_caps import Memory, device_caps, memory_snapshot
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)
KINDS = {
    "linear_attention": "mamba",
    "mamba": "mamba",
    "moe": "expert",
    "attention": "attention",
    "full_attention": "attention",
}


def activation_budget(total, free, reserved, peak, inactive_split=0, *, peak_reserved=0, fraction=1.0):
    memory = Memory(total, free, reserved, inactive_split, fraction)
    return memory.remaining(max(peak, peak_reserved))


def _alloc_retries():
    return int((torch.cuda.memory_stats() or {}).get("num_alloc_retries", 0))


def _plan_cost(options, modes):
    return sum(cost for row, selected in zip(options, modes, strict=True) for m, cost, _ in row if m == selected)


def _shed_budget(budget, used, retries, reserve):
    """Reduce the active SAC budget monotonically after an allocator retry."""
    effective = min(budget, used)
    if effective <= 0:
        return 0
    unit = max(32 << 20, reserve // 2)
    drop = max(effective // (4 if retries >= 2 else 8), unit)
    return max(0, effective - drop)


def prices(layer, kind, shape, live):
    batch, length = shape
    tokens = batch * length
    cfg = layer.config
    hidden = tokens * cfg.hidden_size * 2
    m = layer.mixer
    if kind == "mamba":
        projection = tokens * m.in_proj.out_features * 2
        norm = tokens * m.out_proj.in_features * 4
        state = batch * math.ceil(length / CHUNK) * m.num_heads * m.head_dim * m.ssm_state_size * 4
        costs = [
            0,
            projection,
            projection + norm,
            projection + norm + state,
            max(projection + norm + state + 4 * hidden, live * 2),
        ]
        return {**dict(enumerate(costs)), STATE_ONLY: state}
    elif kind == "expert":
        # E1 reuses the dispatch/receive and integer layout already live on the baseline step.
        # Limit E2/E3 caches to twice balanced load even if a single rank receives every assignment.
        rows = 2 * tokens * cfg.num_experts_per_tok
        relu = rows * cfg.moe_intermediate_size * 2
        out = rows * (getattr(cfg, "moe_latent_size", None) or cfg.hidden_size) * 2
        full = max(live * 2, relu + 2 * out + 10 * hidden)
        return {1: 0, 2: relu, 3: relu + out, 4: full}
    else:
        projections = 2 * tokens * cfg.head_dim * (cfg.num_attention_heads + 2 * cfg.num_key_value_heads)
        context = projections + 2 * tokens * cfg.head_dim * cfg.num_attention_heads + hidden
        costs = {0: 0, 1: projections}
        if "flash" in str(getattr(cfg, "_attn_implementation", "")):
            costs[2] = context + 8 * tokens * cfg.num_attention_heads
            costs[4] = max(live * 2, context + 4 * hidden)
        return costs


def select_graphs(kinds, modes, options, budget, tokens):
    prices_by_mode = [{m: (cost, gain) for m, cost, gain in opts} for opts in options]
    modes = list(modes)
    remaining = budget - sum(costs[m][0] for costs, m in zip(prices_by_mode, modes, strict=True))
    selected = []
    # Try each type of mixer before assigning the rest in decoder order. If no
    # layer of a type is retained, charge both the upgrade and the graph.
    for kind in dict.fromkeys(kinds):
        charge = graph_charge(kind, tokens)
        candidates = []
        for i, costs in enumerate(prices_by_mode):
            if kinds[i] != kind or 4 not in costs:
                continue
            delta = costs[4][0] - costs[modes[i]][0]
            if delta + charge <= remaining and costs[4][1] >= costs[modes[i]][1]:
                candidates.append((delta, -costs[4][1], i))
        if candidates:
            delta, _, i = min(candidates)
            remaining -= delta + charge
            modes[i] = 4
            selected.append(i)
    for i, (kind, mode) in enumerate(zip(kinds, modes, strict=True)):
        charge = graph_charge(kind, tokens)
        if mode == 4 and i not in selected and charge <= remaining:
            selected.append(i)
            remaining -= charge
    return tuple(modes), sorted(selected)


def plan_caches(shape, kinds, options, budget, *, hybrid, blocks):
    """Keep the original plan if every mixer saves state or the net measured saving is zero."""

    def solve(candidates):
        if hybrid:
            return hybrid_modes(shape, kinds, candidates, budget), []
        modes = choose_modes(candidates, budget - (budget // 5 if blocks else 0))
        if blocks:
            return select_graphs(kinds, modes, candidates, budget, math.prod(shape))
        return modes, []

    baseline = [[choice for choice in row if choice[0] != STATE_ONLY] for row in options]
    modes, graphs = solve(baseline)
    if not budget or all(
        mode in (3, 4) or len(row) == len(old) for mode, row, old in zip(modes, options, baseline, strict=True)
    ):
        return modes, graphs

    def saved_us(plan):
        return sum(gain for row, selected in zip(options, plan, strict=True) for m, _, gain in row if m == selected)

    proposed, indices = solve(options)
    gain = saved_us(proposed) - saved_us(modes)
    logger.info("Nemotron state-only caches=%d net replay saving=%d us", proposed.count(STATE_ONLY), gain)
    return (proposed, indices) if gain > 0 else (modes, graphs)


def admit_fp8(shape, free, total, trainable_bytes, *, reserved=0, inactive=0, fraction=1.0):
    # Two moments, a gradient and the two byte-wide orientations of BF16 weights.
    memory = Memory(total, free, reserved, inactive, fraction)
    return small_shape(shape) and memory.fresh >= 4 * trainable_bytes and memory.fresh > 0


class NemotronFP8Step(TrainerCallback):
    def __init__(self, shape):
        self.shape = shape
        self.mixers = []

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        caps = device_caps()
        memory = memory_snapshot()
        trainable = sum(p.nbytes for p in model.parameters() if p.requires_grad)
        local = (
            caps.hopper
            and caps.native_ep
            and admit_fp8(
                self.shape,
                memory.free,
                memory.total,
                trainable,
                reserved=memory.reserved,
                inactive=memory.inactive,
                fraction=memory.fraction,
            )
        )
        agreed = bool(rank_min([int(local)])[0])
        self.mixers = [layer.mixer for layer in plan_layers(model) if getattr(layer, "block_type", "") == "moe"]
        for mixer in self.mixers:
            mixer._fp8_admitted = agreed
        logger.info("Nemotron FP8 admission shape=%s enabled=%s", self.shape, agreed)

    def on_step_begin(self, args, state, control, **kwargs):
        # FSDP can preserve a gathered parameter's version counter across optimizer steps.
        clear_weight_cache()

    def on_train_end(self, args, state, control, **kwargs):
        clear_weight_cache()
        for mixer in self.mixers:
            mixer._fp8_admitted = False
        self.mixers.clear()


def single_stream_experts(shape, mixer):
    """Compare one expanded route input/output pair with both local BF16 weight gradients."""
    if not mixer._local_ep or mixer.expert_tp_size != 1 or not all(type(n) is int and n > 0 for n in shape):
        return False
    experts, hidden, intermediate = mixer.up_proj.shape
    routes = math.prod(shape) * mixer.top_k
    return routes * (hidden + intermediate) > 2 * experts * hidden * intermediate


def overlap_workspace(mixer, tokens):
    """One layer at a time. Reserve shared scratch, two balanced loads and the padded return buffers."""
    if not (
        isinstance(mixer, EPNemotronHMoELayer)
        and mixer._single_stream
        and mixer._plain_shared_expert()
        and type(mixer.fc1_latent_proj) is type(mixer.fc2_latent_proj) is torch.nn.Identity
        and env_flag("HALO_NEMOTRON_EP_DW_OVERLAP", True)
    ):
        return 0
    _, hidden, intermediate = mixer.up_proj.shape
    rows = 2 * tokens * mixer.top_k
    operands = 2 * rows * (hidden + intermediate)
    packets = (rows + tokens) * (2 * padded_wire_hidden(hidden) + 4 * mixer.top_k)
    return graph_charge("expert", tokens) + operands + packets


class NemotronKernelWarmup(TrainerCallback):
    """Select the checked kernels before training, independently of the checkpoint schedule."""

    def on_train_begin(self, args, state, control, **kwargs):
        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            warm_nemotron(device, rank_min)
            if (
                device_caps().portable
                and env_flag("HALO_NEMOTRON_TILED_SSD", True)
                and env_str("HALO_NEMOTRON_SSD", "wave3") == "wave3"
            ):
                warm_state_pass(device)


def _fixed_rows(loader, length):
    # Packed rows may lose different amounts of padding on different ranks.
    dataset = getattr(loader, "dataset", None)
    if isinstance(dataset, TokenMix):
        return dataset.max_length == length
    table = getattr(dataset, "data", None)
    columns = getattr(table, "column_names", ())
    if "input_ids" not in columns or "seq_lengths" in columns:
        return False
    ids = table.column("input_ids")
    if not len(ids) or ids.null_count:
        return False
    widths = pc.min_max(pc.list_value_length(ids)).as_py()
    return widths["min"] == widths["max"] == length


class ActivationBatch:
    """Reuse the last vote only when every rank changes layout together."""

    def __init__(self, first, shape, *, fixed_rows=False):
        self.first = first
        self.shape = shape
        self.fixed_rows = fixed_rows or not is_multi_rank_run()
        self.last_shape = None
        self.admitted = False

    def allows(self, layer, hidden):
        if layer is self.first:
            shape = hidden.shape[:2] if isinstance(hidden, torch.Tensor) and hidden.ndim == 3 else None
            if not self.fixed_rows or shape is None or shape != self.last_shape:
                self.admitted = bool(rank_min([int(fits_activation_budget(hidden, self.shape))])[0])
                self.last_shape = shape
        return self.admitted


class NemotronCheckpointing(TrainerCallback):
    def __init__(self, shape):
        self.shape = shape
        self.hybrid = env_flag("HALO_NEMOTRON_MEM_BUDGET")
        self.steps = 0
        self.original = {}
        self.samples = {}
        self.forwards = {}
        self.modes = ()
        self.budget = 0
        self.graphs = {}
        self.latency = False
        self.overlap = False
        self.shape_token = None
        self.allocator_start = None
        self.last_retries = 0
        self.profile = small_shape(shape)
        self.hopper = False
        self.native = False
        self.fixed_rows = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        packed = env_flag("HALO_NEMOTRON_PACKED_CONV")
        gated = env_flag("HALO_NEMOTRON_GATED_RMS")
        # Use the configured batch on every peer. Local receive counts vary with expert skew.
        mixers = [m for m in model.modules() if isinstance(m, EPNemotronHMoELayer)] if model is not None else []
        schedule = tuple(not nemotron_fp8_enabled() and single_stream_experts(self.shape, m) for m in mixers)
        settings = (
            self.shape,
            self.hybrid,
            packed,
            gated,
            env_flag("HALO_NEMOTRON_SSD_IEEE", True),
            nemotron_ssd_precision(),
            schedule,
        )
        if not agree_across_ranks(settings):
            raise RuntimeError("Nemotron shape, activation policy or kernel selection differs across ranks")
        for mixer, single in zip(mixers, schedule, strict=True):
            mixer.configure_expert_schedule(single)
        logger.info("Nemotron ordered expert GEMM layers %d/%d", sum(schedule), len(schedule))
        if torch.cuda.is_available():
            self.allocator_start = torch.cuda.memory_stats()
        caps = device_caps()
        aligned = (
            len(self.shape) == 2 and all(type(n) is int and n > 0 for n in self.shape) and self.shape[1] % CHUNK == 0
        )
        # Only graph capture needs a private pool. Eager caches use the
        # measured post-optimizer allowance, even for long sequences.
        profile = aligned and caps.portable
        fixed = aligned and _fixed_rows(kwargs.get("train_dataloader"), self.shape[1])
        self.hopper, self.native, self.profile, self.fixed_rows = rank_min(
            [int(caps.hopper), int(caps.native_ep), int(profile), int(fixed)]
        )
        if (packed or gated) and torch.cuda.is_available() and self.hopper:
            warm_mamba(torch.device("cuda"), packed=packed, gated=gated)

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if not self.hybrid and not self.profile:
            return
        if self.shape_token is None and self.steps < 2:
            self.shape_token = training_shape.set(self.shape)
        for graph in self.graphs.values():
            graph.ready = True
        self.steps += 1
        if self.steps != 2:
            return
        layers = plan_layers(model)
        kinds = [KINDS.get(getattr(layer, "block_type", None)) for layer in layers]
        checkpointed = (
            bool(layers)
            and all(kinds)
            and all(
                layer.gradient_checkpointing
                and getattr(getattr(layer, "_gradient_checkpointing_func", None), "_ep_scoped", False)
                for layer in layers
            )
        )
        if not rank_min([int(checkpointed)])[0]:
            logger.warning("Nemotron SAC could not instrument decoder blocks: %s", Counter(kinds))
            return
        if not agree_across_ranks((kinds, self.shape, self.hybrid)):
            raise RuntimeError("Nemotron decoder layout, training shape or activation policy differs across ranks")
        if self.hybrid:
            cfg = layers[0].config
            eligible = (
                cfg.hidden_size == 2688
                and cfg.n_routed_experts == 128
                and cfg.num_experts_per_tok == 6
                and all(isinstance(n, int) and n > 0 for n in self.shape)
                and device_caps().portable
            )
            if not rank_min([int(eligible)])[0]:
                logger.warning("Nemotron memory planner requires Lightning with scoped checkpoints")
                return
        logger.info("Nemotron SAC profiling %d decoder blocks %s", len(layers), Counter(kinds))
        for i, (layer, kind) in enumerate(zip(layers, kinds, strict=True)):
            original = layer._gradient_checkpointing_func
            self.original[layer] = original
            if kind == "mamba":
                self.forwards[layer.mixer.in_proj] = layer.mixer.in_proj.forward
                self.forwards[layer.mixer.norm] = layer.mixer.norm.forward
                install_projection(layer.mixer.in_proj)
                install_norm(layer.mixer.norm)
            if kind == "attention":
                projections = tuple(getattr(layer.mixer, n, None) for n in ("q_proj", "k_proj", "v_proj"))
                plain = all(
                    type(p) is torch.nn.Linear and p.bias is None and not p._forward_hooks and not p._forward_pre_hooks
                    for p in projections
                )
                output = getattr(layer.mixer, "o_proj", None)
                if (
                    plain
                    and type(layer.mixer).__name__ == "NemotronHAttention"
                    and type(output) is torch.nn.Linear
                    and output.bias is None
                    and not output._forward_hooks
                    and not output._forward_pre_hooks
                ):
                    self.forwards[layer.mixer] = layer.mixer.forward
                    install_attention(layer.mixer, projections)
                for index, proj in enumerate(projections):
                    if isinstance(proj, torch.nn.Linear):
                        self.forwards[proj] = proj.forward
                        install_projection(proj, projections if plain else (), index)
            layer._gradient_checkpointing_func = self.instrument(original, i, kind)

    def instrument(self, original, index, kind):
        @functools.wraps(original)
        def wrapper(function, *args, **kwargs):
            def measured(*inputs, **options):
                scope = active_recompute_scope()
                if scope is None or not scope.is_recompute:
                    return function(*inputs, **options)
                hidden = inputs[0] if inputs else options.get("hidden_states")
                if not fits_activation_budget(hidden, self.shape) or math.prod(hidden.shape[:2]) != math.prod(
                    self.shape
                ):
                    return function(*inputs, **options)
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                before = torch.cuda.memory_allocated()
                start.record()
                events = {}
                token = profile_events.set(events)
                try:
                    with AttentionTimer() if kind == "attention" else nullcontext():
                        out = function(*inputs, **options)
                finally:
                    profile_events.reset(token)
                end.record()
                self.samples[index] = max(0, torch.cuda.memory_allocated() - before), start, end, events
                return out

            return original(measured, *args, **kwargs)

        return wrapper

    def on_step_end(self, args, state, control, **kwargs):
        if not self.original or self.steps < 2:
            return
        # A zero budget is final. The step-three call census is still useful,
        # but there are no optional caches left to evict on later steps.
        # Check every warmup step through step 5 so retry shedding finishes before measured steps,
        # then sample periodically every four steps.
        if self.steps > 3 and not self.budget:
            return
        if self.steps > 5 and self.steps % 4:
            return
        memory = memory_snapshot()
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        headroom = activation_budget(
            memory.total,
            memory.free,
            memory.reserved,
            peak_alloc,
            memory.inactive,
            fraction=memory.fraction,
            peak_reserved=peak_reserved if self.hybrid else 0,
        )
        if self.steps == 2:
            if len(self.samples) != len(self.original):
                headroom = 0
            reserved_headroom = memory.remaining(peak_reserved) if not self.hybrid and peak_reserved > 0 else headroom
            self.budget, res_budget, ceiling = rank_min([headroom, reserved_headroom, memory.ceiling])
            if not res_budget:
                self.budget = 0
            if self.hopper and self.native and not self.hybrid and env_flag("HALO_NEMOTRON_LOW_LATENCY"):
                if nemotron_fp8_enabled():
                    raise ValueError("Low-latency dispatch and FP8 transport are mutually exclusive")
                # Keep the separate RDMA arena, worst-case sorted receives and return packets out of SAC.
                depth = os.environ.get("NVSHMEM_QP_DEPTH", "")
                ready = depth.isdecimal() and int(depth) >= MIN_QUEUE_DEPTH
                self.latency = self.budget >= TRANSPORT_BYTES + ceiling // 16 and bool(rank_min([int(ready)])[0])
                logger.info("Nemotron low-latency admission enabled=%s", self.latency)
                if self.latency:
                    self.budget -= TRANSPORT_BYTES
            if self.hopper and nemotron_fp8_enabled():
                self.budget = max(0, self.budget - ceiling // 32)
            tokens = math.prod(self.shape)
            charges = tuple(
                overlap_workspace(layer.mixer, tokens)
                for layer in self.original
                if KINDS[layer.block_type] == "expert"
            )
            if not agree_across_ranks(charges):
                raise RuntimeError("Nemotron expert overlap requirements differ across ranks")
            workspace = max(charges, default=0)
            self.overlap = not self.latency and 0 < workspace < self.budget
            if self.overlap:
                self.budget -= workspace
            if not self.hybrid:
                self.budget = min(self.budget, 2 * res_budget)
            logger.info(
                "Nemotron expert overlap enabled=%s workspace=%d reserved_headroom=%d peak_alloc=%d peak_reserved=%d",
                self.overlap,
                workspace,
                res_budget,
                peak_alloc,
                peak_reserved,
            )
            torch.cuda.synchronize()
            options = []
            layers = list(self.original)
            names = ("total", "projection", "norm", "state", "up", "down", "attention")
            sizes, times = [], []
            for i in range(len(layers)):
                sample = self.samples.get(i)
                if sample is None:
                    sizes.append(0)
                    times.extend([0] * len(names))
                    continue
                live, start, end, events = sample
                sizes.append(live)
                events["total"] = [(start, end)]
                times.extend(round(sum(a.elapsed_time(b) * 1000 for a, b in events.get(name, []))) for name in names)
            sizes, times = rank_max(sizes), rank_min(times)
            for i, layer in enumerate(layers):
                us, projection, norm, state, up, down, attention = times[i * len(names) : (i + 1) * len(names)]
                kind = KINDS[layer.block_type]
                choices = prices(layer, kind, self.shape, sizes[i])
                if kind == "mamba" and not state:
                    # Only the tiled scan reports this event. Require it on every rank.
                    choices.pop(3, None)
                    choices.pop(STATE_ONLY)
                # A stored boundary state avoids a second scan in backward too.
                savings = {
                    "mamba": (0, projection, projection + norm, projection + norm + 2 * state, us + state),
                    "attention": (0, projection, attention, 0, us),
                    "expert": (0, 1, 1 + up, 1 + up + down, us + 1),
                }[kind]
                options.append(
                    [(m, cost, 2 * state if m == STATE_ONLY else savings[m]) for m, cost in choices.items()]
                )
            logger.info(
                "Nemotron SAC samples=%d/%d memory=%s replay_us=%s", len(self.samples), len(layers), sizes, times
            )
            self.options = options
            self.samples.clear()
            self.last_retries = _alloc_retries()
        else:
            retries = _alloc_retries()
            retry_delta = max(0, retries - self.last_retries)
            self.last_retries = retries
            if self.steps == 3:
                headroom, neg_retries, reserve, *seen = rank_min(
                    [
                        headroom,
                        -retry_delta,
                        memory.reserve,
                        *(getattr(layer, "_nemotron_sac_calls", 0) for layer in self.original),
                    ]
                )
                logger.info("Nemotron SAC observed block calls %s", seen)
            else:
                headroom, neg_retries, reserve = rank_min([headroom, -retry_delta, memory.reserve])
            retry_delta = -neg_retries
            if not self.budget:
                return
            if headroom <= 0:
                # A peer reached the safety reserve. Drop all optional caches on every rank.
                self.budget = 0
                self.overlap = False
                self.latency = False
            elif retry_delta > 0:
                used = _plan_cost(self.options, self.modes)
                self.budget = _shed_budget(self.budget, used, retry_delta, reserve)
                if not self.budget:
                    self.overlap = False
                    self.latency = False
                logger.info(
                    "Nemotron SAC shedding step=%d alloc_retries=%d used=%d new_budget=%d overlap=%s",
                    self.steps,
                    retry_delta,
                    used,
                    self.budget,
                    self.overlap,
                )
            else:
                return
        # Set aside graph memory before filling the budget with partial checkpoint caches.
        blocks = (
            self.hopper
            and small_shape(self.shape)
            and not self.hybrid
            and env_str("HALO_NEMOTRON_GRAPH", "blocks") == "blocks"
            and self.steps == 2
        )
        kinds = [KINDS[layer.block_type] for layer in self.original]
        self.modes, indices = plan_caches(
            self.shape, kinds, self.options, self.budget, hybrid=self.hybrid, blocks=blocks
        )
        self.graphs = {i: BlockGraph(self.shape) for i in indices}
        tokens = math.prod(self.shape)
        if not agree_across_ranks((self.modes, tuple(self.graphs))):
            raise RuntimeError("Nemotron checkpoint or graph plans differ across ranks")
        logger.info("Nemotron training graph plan %s", Counter(kinds[i] for i in self.graphs))
        batch = ActivationBatch(next(iter(self.original)), self.shape, fixed_rows=self.fixed_rows)
        if not self.budget and self.shape_token is not None:
            training_shape.reset(self.shape_token)
            self.shape_token = None
            clear_graphs()
        for i, ((layer, original), selected) in enumerate(zip(self.original.items(), self.modes, strict=True)):
            if kinds[i] == "expert":
                layer.mixer._overlap_tokens = tokens if self.overlap and overlap_workspace(layer.mixer, tokens) else 0
                layer.mixer._latency_tokens = tokens if self.latency and selected == 4 else 0
            layer._gradient_checkpointing_func = (
                operator_checkpoint(original, layer, kinds[i], selected, batch, self.graphs.get(i))
                if self.budget
                else original
            )
        logger.info("Nemotron SAC shape=%s budget=%d modes=%s", self.shape, self.budget, self.modes)

    def on_train_end(self, args, state, control, **kwargs):
        if self.allocator_start is not None:
            stats = torch.cuda.memory_stats()
            deltas = {
                k: stats[k] - self.allocator_start.get(k, 0)
                for k in ("num_alloc_retries", "num_sync_all_streams", "num_device_alloc", "num_device_free")
                if k in stats
            }
            logger.info("Nemotron allocator deltas over training %s", deltas)
            self.allocator_start = None
        for layer, original in self.original.items():
            layer._gradient_checkpointing_func = original
            if KINDS[layer.block_type] == "expert":
                layer.mixer._latency_tokens = 0
                layer.mixer._overlap_tokens = 0
        if self.shape_token is not None:
            training_shape.reset(self.shape_token)
            self.shape_token = None
        self.original.clear()
        self.graphs.clear()
        self.last_retries = 0
        clear_graphs()
        for module, original in self.forwards.items():
            module.forward = original
        self.forwards.clear()
