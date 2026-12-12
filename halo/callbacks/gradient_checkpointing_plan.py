"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import pyarrow.compute as pc
import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.kernels.qwen35_replay_graph import segment_graphs
from halo.models.expert_gate_checkpointing import checkpointed_gate_caps, gate_retention_caps
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    candidate_policies,
    ep_activation_budget,
    ep_activation_fraction,
    ep_policies,
    ep_policy_peaks,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_policy,
)
from halo.models.introspection.loops import is_looped
from halo.runtime.collectives import barrier
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.device_caps import memory_snapshot
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
_EAGER_SAMPLE = MEASURE_STEP + 1
_CAPTURE_STEP = _EAGER_SAMPLE + 1
_REPLAY_SAMPLE = _CAPTURE_STEP + 1
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]
    free: Callable[[], int] | None = None
    ceiling: Callable[[], int] | None = None


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
    lambda: memory_snapshot().fresh,
    lambda: memory_snapshot().ceiling,
)


class _ActivationBytes:
    """Count complete backing allocations saved for one backward, including aliased views once."""

    def __init__(self, layer, args):
        persistent = (*layer.parameters(), *layer.buffers(), *args)
        self.excluded = {
            x.untyped_storage().data_ptr() for x in persistent if isinstance(x, torch.Tensor) and type(x) in (torch.Tensor, torch.nn.Parameter)
        }
        self.saved = {}

    def pack(self, tensor):
        x = tensor.detach()
        if type(x) is not torch.Tensor:
            # Subclasses (e.g. DTensor) may not expose a single local storage.
            self.complete = False
            return x
        storage = x.untyped_storage()
        ptr = storage.data_ptr()
        if ptr and ptr not in self.excluded:
            self.saved[ptr] = storage.nbytes()
        return x

    complete = True


def retention_floor(fingerprint, floor, free, saved, complete):
    """COLLECTIVE. Require a complete storage measurement on every rank for fine-grained retention."""
    cost = sum(saved)
    measured = complete and bool(saved) and len(saved) == fingerprint.get("num_layers", len(saved)) and all(saved)
    required = int(not measured or free < cost)
    if fingerprint.get("ep_tail_planning") and not measured:
        required = fingerprint["num_layers"]  # Only the fully checkpointed step was priced reliably.
    agreed = -rank_min([-required])[0]
    logger.info("EP retention: free=%d activation_bytes=%d measured=%s minimum_policy=%d", free, cost, measured, agreed)
    return max(floor, agreed)



class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader, *, price_layers=False, measure_saved=False):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._in_backward_recompute = False
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        self.resident = reader.allocated() if price_layers else 0
        self.costs = [0] * len(self._checkpoint_funcs)
        self.measure_saved = measure_saved
        self.saved_bytes = [0] * len(self._checkpoint_funcs)
        self.complete = True
        self.layers = list(self._checkpoint_funcs)
        self.gate_prices = [0] * len(self._checkpoint_funcs)
        self.replay_end = [0] * len(self._checkpoint_funcs)
        self.pool_at_end = [0] * len(self._checkpoint_funcs)
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            if price_layers:
                layer._halo_price_eager_activations = True
                if (mlp := getattr(layer, "mlp", None)) is not None:
                    if measure_saved:
                        mlp._halo_split_extra_bytes = 0
                    mlp._halo_measured_gate_bytes = 0
                    mlp._halo_gate_byte_cap = 0
                for child in (getattr(layer, "mlp", None), getattr(layer, "linear_attn", None)):
                    if child is not None:
                        child._halo_price_eager_activations = True
            layer._gradient_checkpointing_func = self._measuring(checkpoint, index)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = checkpoint
            if hasattr(layer, "_halo_price_eager_activations"):
                if (mlp := getattr(layer, "mlp", None)) is not None:
                    self.gate_prices[index] = mlp._halo_measured_gate_bytes
                    del mlp._halo_measured_gate_bytes
                    if hasattr(mlp, "_halo_split_extra_bytes"):
                        del mlp._halo_split_extra_bytes
                del layer._halo_price_eager_activations
                for child in (getattr(layer, "mlp", None), getattr(layer, "linear_attn", None)):
                    if child is not None:
                        del child._halo_price_eager_activations
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, checkpoint: Callable, index: int) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            if args and isinstance(args[0], torch.Tensor):
                # A view can share an entire flat allocation. Credit only its logical input size.
                self._layer_input = min(args[0].numel() * args[0].element_size(), args[0].untyped_storage().nbytes())
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        previous = segment_graphs.stats["capture_allocated"]
        if self.measure_saved:
            measure = _ActivationBytes(self.layers[index], args)
            with torch.autograd.graph.saved_tensors_hooks(measure.pack, lambda value: value):
                output = function(*args, **kwargs)
            self.complete &= measure.complete
            mlp = getattr(self.layers[index], "mlp", None)
            extra = getattr(mlp, "_halo_split_extra_bytes", 0)
            self.saved_bytes[index] = max(self.saved_bytes[index], sum(measure.saved.values()) + extra)
        else:
            output = function(*args, **kwargs)
        end = self._reader.allocated()
        cost = end - start
        if segment_graphs.trial == "capture":
            # The same pool serves every layer. Only the activation delta
            # repeats for each additional layer the plan keeps.
            cost -= segment_graphs.stats["capture_allocated"] - previous
            self.pool_at_end[index] = sum(segment_graphs.pool_bytes.values())
        self._recompute.append(cost)
        if self.measure_saved:
            cost = max(cost, self.saved_bytes[index] + self._layer_input)
        self.costs[index] = max(self.costs[index], cost)
        self.replay_end[index] = max(self.replay_end[index], end)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") not in (1, RUN_PLAN_VERSION):
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so the minimum recompute policy index is {world_floor}. Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def _admit_split_experts(model, config):
    # One decision before the first step replaces per-layer device scalar reads.
    layers = [module for _, module in named_ep_layers(model)]
    local = bool(layers) and bool(getattr(config, "bf16", False)) and all(
        module.supports_split_experts() for module in layers
    )
    admitted = bool(rank_min([int(local)])[0])
    for module in layers:
        module._split_admitted = admitted


def activate_fixed_length_ep_plan(args, config, model, parallel, dataset, metadata, is_vlm):
    """Check Arrow offsets on each training shard. A fixed-width text corpus may be
    stamped unpacked when each row is one causal sequence without document boundaries."""
    if not (
        env_flag("HALO_OPT_HF_AUTOGC", True)
        and getattr(model.config, "model_type", None) in ("qwen3_5_moe", "qwen3_5_moe_text")
        and parallel.ep_group_size == 8
        and parallel.pp_size == parallel.cp_size == parallel.tp_size == parallel.expert_tp_size == 1
        and metadata is not None
        and not is_vlm and not args.tree_packing and not args.token_sources
        and not args.gates_mtp_acceptance
        and config.gradient_checkpointing and not config.torch_compile and not config.auto_find_batch_size
        and config.gradient_accumulation_steps == 1
        and (config.gradient_checkpointing_kwargs or {}).get("use_reentrant") is True
        and not (config.gradient_checkpointing_kwargs or {}).get("offload")
        and "every_n_layers" not in (config.gradient_checkpointing_kwargs or {})
        and not (getattr(args, "_checkpoint_plan_explicit", True) and args.gradient_checkpointing_plan == "off")
    ):
        return False

    table = getattr(dataset, "data", None)
    fixed = False
    if table is not None and "input_ids" in table.column_names:
        ids = table.column("input_ids")
        lengths = pc.min_max(pc.list_value_length(ids)).as_py()
        fixed = ids.null_count == 0 and lengths["min"] == lengths["max"] == config.max_length
    if not rank_min([int(fixed)])[0]:
        return False
    if env_flag("HALO_OPT_HF_TWO_CHUNK_EP"):
        _admit_split_experts(model, config)
    args.gradient_checkpointing_plan = "auto"
    return True


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


def resolve_ep_allocation(policies, peaks, budget, floor, prices, *, prefer_gates):
    """COLLECTIVE. Fit each policy on each rank before allocating leftover bytes to checkpoint frames."""
    caps = []
    # Prioritize gate reuse only when almost the entire stack fits. Otherwise
    # keep a non-recomputed suffix and pay for gates out of the remaining bytes.
    if prices and prefer_gates:
        spare = rank_min([budget - peaks[-1]])[0]
        candidate = gate_retention_caps(prices, spare)
        if 8 * sum(bool(c) for c in candidate) >= 7 * len(prices):
            caps = candidate
    if caps:
        peaks = [
            peak + sum(checkpointed_gate_caps(caps, *policy))
            for peak, policy in zip(peaks, policies, strict=True)
        ]
    excess = rank_max([peak - budget for peak in peaks])
    index = next(i for i in range(floor, len(policies)) if excess[i] <= 0 or policies[i] == (1, 0))
    if not prices or caps:
        return index, checkpointed_gate_caps(caps, *policies[index]), peaks[index], excess

    # Only checkpointed layers can use a gate. Prices are maxima across ranks, and
    # -excess is the minimum remaining number of bytes across those same ranks.
    live = checkpointed_gate_caps(prices, *policies[index])
    caps = gate_retention_caps(live, max(0, -excess[index]))
    return index, caps, peaks[index] + sum(caps), excess


def agree_replay(eager_ns: int, replay_ns: int, valid: bool) -> bool:
    """COLLECTIVE. Require a strict 2% reduction in the slowest rank's elapsed time."""
    eager, replay, veto = rank_max([eager_ns, replay_ns, int(not valid or min(eager_ns, replay_ns) <= 0)])
    keep = not veto and 100 * replay < 98 * eager
    logger.info(
        "Qwen warmup max step time (ms) eager=%.3f replay=%.3f veto=%d keep_replay=%s",
        eager / 1e6, replay / 1e6, veto, keep,
    )
    return keep


def _backwards():
    return segment_graphs.stats["backward"] + segment_graphs.stats["retained_backward"]


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Price activation retention at steady state and apply a rank-uniform plan.
    Eligible fixed-length runs also price and time decoder replay before committing to it."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._compare = context.fingerprint.get("ep_compare_replay", False)
        self._eager_plan: GradientCheckpointingPlan | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        step = self._steps_begun
        fp = self.context.fingerprint
        capture = self._compare and step == _CAPTURE_STEP
        if self._compare:
            segment_graphs.input_shape = None
            if step == 1:
                segment_graphs.trial = "eager"
                if state.max_steps - state.global_step < _REPLAY_SAMPLE:
                    self._compare = False
            elif capture:
                # Run the same fully checkpointed probe with graph storage live.
                # Only unused allocator blocks are returned before private pools grow.
                apply_checkpointing_policy(model, 1)
                torch.cuda.empty_cache()
                segment_graphs.trial = "capture"
                segment_graphs.sealed = False
                segment_graphs.capture_limit = self._pool_budget
            elif step in (_EAGER_SAMPLE, _REPLAY_SAMPLE):
                self._before = _backwards()
                torch.cuda.synchronize()
                barrier()
                self._start_ns = time.perf_counter_ns()
        if step == MEASURE_STEP or capture:
            if fp.get("ep_segments"):
                segment_graphs.sealed = not capture
            self._probe = StepMemoryProbe(
                model, self.reader, price_layers=self.context.fixed_length_rows,
                measure_saved=fp.get("ep_retention_guard", False),
            )

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._compare and self._steps_begun in (_EAGER_SAMPLE, _REPLAY_SAMPLE):
            self._finish_sample(args, model)
            return
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        reading = probe.close()
        capture = self._compare and self._steps_begun == _CAPTURE_STEP
        if capture:
            reading = self._finish_capture(probe, reading)
            if reading is None:
                self._restore_eager(args, model)
                return
        else:
            # A rank raising alone would strand its peers in the reduction.
            reject_across_ranks(
                None if reading is not None else "no checkpointed layer recomputed in the measured step",
                "The checkpointing plan's measurement",
            )
        world = step_memory_across_ranks(reading)
        tail = 0
        caps = []
        if self.context.fixed_length_rows:
            local_budget = self._activation_budget(probe, reading, capture)
            fine = self.context.fingerprint.get("ep_tail_planning", False)
            strides = candidate_policies(self.context.num_layers)
            policies = ep_policies(self.context.num_layers) if fine else [(s, 0) for s in strides]
            if all(probe.replay_end) and (not self._compare or self._matches_batch()):
                local = ep_policy_peaks(reading, probe.costs, probe.replay_end, policies)
            else:
                local = [self.total_device_bytes + 1] * (len(policies) - 1) + [reading.peak]
            prices = []
            fingerprint = self.context.fingerprint
            if fingerprint.get("ep_gate_sac") and self.floor_index == 0:
                prices = rank_max(probe.gate_prices)
            floor = self.floor_index
            if fingerprint.get("ep_retention_guard"):
                free = self.reader.free() if self.reader.free and probe.measure_saved else 0
                if self._compare:
                    # Ordinary activations can reuse cached blocks. Only graph
                    # allocation requires fresh storage outside those blocks.
                    free = max(0, local_budget - probe.resident)
                floor = retention_floor(
                    fingerprint, floor, free,
                    probe.saved_bytes, probe.complete and all(probe.replay_end),
                )
            index, caps, predicted, excess = resolve_ep_allocation(
                policies, local, local_budget, floor, prices,
                prefer_gates=fingerprint.get("ep_prefer_gates", False),
            )
            # Even the fully checkpointed fallback must fit with all pools resident.
            if capture and excess[index] > 0:
                logger.info("Keeping eager execution because replay exceeds the budget by %d bytes.", excess[index])
                self._restore_eager(args, model)
                return
            every_n, tail = policies[index]
            budget = local_budget
            logger.info(
                "EP gate cap bytes=%d across %d layers, worst rank spare after caps=%d",
                sum(caps), sum(bool(c) for c in caps), rank_min([budget - predicted])[0],
            )
            logger.info("EP checkpoint rank-local resident=%d budget=%d costs=%s replay_end=%s "
                        "policy=%s local_peaks=%s worst_excess=%s",
                        probe.resident, budget, probe.costs, probe.replay_end, policies[index], local, excess)
        else:
            budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
            every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint,
                                              unchecked_tail=tail, gate_byte_caps=caps)
        self._install(args, model)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floor index={self.floor_index}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"unchecked tail={tail}, predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))

    def _activation_budget(self, probe, reading, capture):
        fraction = self.context.fingerprint["ep_activation_fraction"]
        # Both replay trials must fit the fully checkpointed step. Reserve slack
        # on the extra activations and graph storage above its measured peak.
        baseline = reading.peak if self._compare else probe.resident
        budget = ep_activation_budget(reading, self.total_device_bytes, baseline, fraction)
        if self.reader.ceiling is not None:
            # The activation budget already accounts for allocator fragmentation.
            budget = min(budget, self.reader.ceiling())
        if self._compare:
            # Both arms share the eager ceiling even if free memory subsequently grows.
            if capture:
                self._replay_budget = min(budget, self._eager_budget)
                return self._replay_budget
            self._eager_budget = budget
            self._pool_budget = max(0, budget - reading.peak) if self._matches_batch() else 0
        return budget

    def _finish_sample(self, args, model):
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns() - self._start_ns
        hits = _backwards() - self._before
        if self._steps_begun == _EAGER_SAMPLE:
            self._eager_ns = elapsed
            self._eager_plan = self.plan
            valid = self._matches_batch() and not hits and self._pool_budget > 0
            if not rank_min([int(valid)])[0]:
                self._compare = False
                logger.info("Keeping eager execution after a batch mismatch or insufficient graph space.")
            return
        self._compare = False
        valid = self._matches_batch() and hits > 0 and self.reader.peak() <= self._replay_budget
        if not agree_replay(self._eager_ns, elapsed, valid):
            self._restore_eager(args, model)

    def _finish_capture(self, probe, reading):
        segment_graphs.sealed = True
        segment_graphs.capture_limit = None
        pool = sum(segment_graphs.pool_bytes.values())
        logger.info("Qwen captured bytes=%d limit=%d events=%s", pool, self._pool_budget, dict(segment_graphs.stats))
        valid = (
            reading is not None and all(probe.replay_end) and self._matches_batch()
            and 0 < pool <= self._pool_budget and _backwards() > 0
        )
        if not rank_min([int(valid)])[0]:
            logger.info("Keeping eager execution after incomplete capture or a missing layer measurement.")
            return None
        segment_graphs.trial = "replay"
        # Capture happens in reverse layer order. Price pools missing from each
        # observation without reducing the unsampled backward workspace.
        workspace = max(0, reading.backward_peak - max(probe.replay_end))
        probe.resident += pool
        for i, seen in enumerate(probe.pool_at_end):
            probe.replay_end[i] += pool - seen
        return replace(
            reading, head_phase_peak=reading.head_phase_peak + pool,
            backward_peak=max(probe.replay_end) + workspace,
        )

    def _matches_batch(self):
        fp = self.context.fingerprint
        return segment_graphs.input_shape == (fp["per_device_train_batch_size"], fp["max_length"])

    def _restore_eager(self, args, model):
        self._compare = False
        segment_graphs.clear()
        segment_graphs.sealed = True
        segment_graphs.trial = "eager"
        self.plan = self._eager_plan
        self._install(args, model)

    def _install(self, args, model):
        agree_plan(self.plan)
        apply_checkpointing_policy(
            model, self.plan.every_n_layers, self.plan.unchecked_tail,
            direct_experts=bool(self.context.fingerprint.get("ep_tail_planning")),
        )
        caps = self.plan.gate_byte_caps
        if caps:
            for layer, cap in zip(plan_layers(model), caps, strict=True):
                if getattr(layer, "mlp", None) is not None:
                    layer.mlp._halo_gate_byte_cap = cap
            logger.info("Per-layer checkpoint gate/up byte limits: %s", caps)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
    fixed_length_rows: bool = False,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    context = replace(context, fixed_length_rows=fixed_length_rows)
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    if fixed_length_rows:
        fingerprint["ep_retention_guard"] = True
        fingerprint["ep_segments"] = env_flag("HALO_OPT_HF_SEGMENTS")
        fingerprint["ep_activation_fraction"] = ep_activation_fraction()
        fingerprint["ep_gate_sac"] = (
            env_flag("HALO_OPT_HF_GATE_UP_SAC", True)
            and env_flag("HALO_OPT_EP_BWD_DW_OVERLAP", True)
            and env_flag("HALO_OPT_REPLAY_MOE_SORT", True)
            and not env_flag("HALO_OPT_HF_TWO_CHUNK_EP")
        )
        fingerprint["ep_price_master"] = env_flag("HALO_OPT_HF_PRICE_MASTER")
        fingerprint["ep_layer_states"] = env_flag("HALO_OPT_HF_LAYER_STATES")
        fingerprint["ep_split"] = env_flag("HALO_OPT_HF_TWO_CHUNK_EP")
        if fingerprint["ep_split"]:
            fingerprint["ep_split_backward"] = env_flag("HALO_OPT_HF_SPLIT_BACKWARD", True)
        if env_flag("HALO_OPT_HF_FLAT_REPLICA_GRADS"):
            fingerprint["ep_flat_replica_grads"] = True
        fingerprint["ep_prefer_gates"] = not (fingerprint["ep_price_master"] or env_flag("HALO_OPT_HF_FP8_MOE"))
        fingerprint["ep_fp8_moe"] = env_flag("HALO_OPT_HF_FP8_MOE")
        fingerprint["ep_fp8_dispatch"] = env_flag("HALO_OPT_HF_FP8_DISPATCH")
        fingerprint["ep_fp8_weight_cache"] = env_flag("HALO_OPT_HF_FP8_WEIGHT_CACHE", True)
        fingerprint["ep_fp8_dx"] = env_flag("HALO_OPT_HF_FP8_DX")
        fingerprint["ep_tail_planning"] = env_flag("HALO_OPT_HF_FINE_GC", True)
        fingerprint["ep_compare_replay"] = (
            fingerprint["ep_segments"] and fingerprint["ep_layer_states"]
            and env_flag("HALO_OPT_HF_REPLAY_GRAPHS", True)
            and not fingerprint["ep_fp8_dispatch"] and not fingerprint["ep_fp8_moe"]
        )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)
