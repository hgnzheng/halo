"""Measure checkpoint memory and compare eager retention with warmed Muse decoder replay."""

import logging
from dataclasses import replace

import torch
import torch.distributed as dist
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, StepMemoryProbe
from halo.distributed.tensor_parallel.muse_glimmer.checkpoint_budget import adapt, apply_retention, peak_limit
from halo.distributed.tensor_parallel.muse_glimmer.residency import ResidencyProbe, set_residency
from halo.distributed.tensor_parallel.muse_glimmer.scores import clear_score_cache
from halo.kernels.cuda_nvrtc.runtime import activate
from halo.runtime.adaptive_plan import select_equal_memory_plan
from halo.runtime.consensus import reject_divergent_settings

logger = logging.getLogger(__name__)


class MuseMemoryCallback(TrainerCallback):
    def __init__(self):
        self.steps = 0
        self.probe = None
        self.shape_hook = None
        self.observed = None
        self.retained = []
        self.active = []
        self.trial = None
        self.eager_upgraded = 0
        self.price = 0
        self.weights = None
        self.units = 0

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if self.probe is not None:
            self.shape_hook.remove()
            self.probe.close()
            self.probe = None
        if self.weights is not None:
            self.weights.remove()
            self.weights = None
        if getattr(model, "_muse_fsdp_units", None):
            set_residency(model, len(model._muse_fsdp_units))
        self.units = 0
        for layer in (*self.retained, *self.active):
            layer._muse_keep_attention = False
            layer.gradient_checkpointing = True
        self.retained = []
        self.active = []
        self.trial = None
        self.steps = 0
        self.observed = None
        if getattr(model, "_muse_graph_length", 0):
            text = model.model.language_model
            text._muse_replay.graphs.clear()
            text._muse_replay.stream = None
            text._muse_replay.sealed = False
            text._muse_replay.varlen = None
            model._muse_trial = None
            for layer in text.layers:
                layer._muse_capture = False
        clear_score_cache()
        activate({})

    def observe_input(self, module, inputs, kwargs):
        x = inputs[0] if inputs else kwargs["hidden_states"]
        self.observed = (*x.shape[:2], x.element_size())

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self.steps += 1
        if self.steps == 1 and args.max_length and getattr(model, "_muse_residency", False):
            # Start the memory probe from a decoder that releases all units.
            # The parent already retains every unit, so its peak is not a valid baseline.
            reject_divergent_settings(
                {"Muse units": getattr(model, "_muse_fsdp_units", ())},
                "Muse decoder residency",
                "Use identical FSDP groups on all ranks.",
            )
            set_residency(model, 0)
        if self.steps == 2 and args.max_length:
            if getattr(model, "_muse_fsdp_units", None):
                self.weights = ResidencyProbe(model)
            # Preserve the run-wide peak for other callbacks.
            self.probe = StepMemoryProbe(model, replace(CUDA_MEMORY, reset_peak=lambda: None))
            self.shape_hook = model.model.language_model.layers[0].register_forward_pre_hook(
                self.observe_input, with_kwargs=True
            )
        if self.steps == 3 and getattr(model, "_muse_trial", None) is not None:
            model._muse_step_layout = None
            self.trial = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            self.trial[0].record()
        elif self.steps == 4 and self.trial:
            text = model.model.language_model
            plan = model._muse_trial
            self.before = torch.cuda.memory_allocated(next(model.parameters()).device)
            self.eager_count = len(self.active)
            self.eager_upgraded = sum(not layer.gradient_checkpointing for layer in self.active)
            choice = plan.allocation(len(text.layers))
            self.units = choice.units
            set_residency(model, self.units)
            self.active = apply_retention(text.layers, choice.layers, capture=True)
            text._muse_replay.calls = 0
        elif self.steps == 5 and self.trial:
            model.model.language_model._muse_replay.calls = 0
            self.trial[2].record()

    def _recheck(self, model, layers, price, segment=1):
        """COLLECTIVE. Roll back entire capture segments together after the first live step."""
        device = next(model.parameters()).device
        excess = torch.cuda.max_memory_allocated(device) - peak_limit(device)
        drop = torch.tensor(max(0, -(-excess // price)), device=device, dtype=torch.int64)
        dist.all_reduce(drop, op=dist.ReduceOp.MAX)
        requested = int(drop.item())
        if requested and self.units:
            # An underestimated peak invalidates the measured weight arm too.
            set_residency(model, 0)
            self.units = 0
        count = min(len(layers), -(-requested // segment) * segment)
        for layer in layers[:count]:
            layer._muse_keep_attention = False
            layer.gradient_checkpointing = True
        return layers[count:]

    def _capture_complete(self, model):
        """COLLECTIVE. Price live static buffers and reject any incomplete capture before timing replay."""
        text = model.model.language_model
        replay = text._muse_replay
        replay.sealed = True
        device = next(model.parameters()).device
        plan = model._muse_trial
        growth = replay.storage_bytes(torch.cuda.memory_allocated(device) - self.before)
        vote = torch.tensor(
            [max(plan.pool, growth), int(replay.calls != len(text.layers))], dtype=torch.int64, device=device
        )
        dist.all_reduce(vote, op=dist.ReduceOp.MAX)
        pool, missed = vote.tolist()
        model._muse_trial = plan = replace(plan, pool=pool)
        choice = plan.allocation(len(text.layers))
        if missed or not choice.layers:
            self._restore_eager(model)
            return
        self.units = choice.units
        set_residency(model, self.units)
        active = apply_retention(text.layers, choice.layers, capture=True)
        self.active = self._recheck(model, active, plan.price, plan.segment)
        if not self.active:
            self._restore_eager(model)
        else:
            logger.info(
                "Muse replay retention %d/%d after pool charge of %d bytes", len(self.active), len(text.layers), pool
            )

    def _restore_eager(self, model):
        text = model.model.language_model
        replay = text._muse_replay
        replay.graphs.clear()
        replay.stream = None
        self.units = model._muse_eager.units if hasattr(model, "_muse_eager") else 0
        set_residency(model, self.units)
        self.active = apply_retention(
            text.layers, self.eager_count, selective=model._muse_selective, upgraded=self.eager_upgraded
        )
        self.trial = None
        logger.info("Muse decoder released graph storage, restored %d eager layers", len(self.active))

    def _finish_trial(self, model):
        eager, stop, graph, end = self.trial
        end.record()
        end.synchronize()
        text = model.model.language_model
        plan = model._muse_trial
        complete = text._muse_replay.calls == len(text.layers)
        choice = select_equal_memory_plan(
            lambda _: eager.elapsed_time(stop),
            lambda _: graph.elapsed_time(end) if complete else float("inf"),
            plan.budget,
            graph_pool_bytes=plan.pool,
            min_gain=0.02,
        )
        if choice.mode == "eager":
            self._restore_eager(model)
        self.trial = None
        logger.info(
            "Muse selected %s, graph %.2f ms, eager %.2f ms, pool charge %d bytes",
            choice.mode,
            choice.graph_cost,
            choice.eager_cost,
            plan.pool,
        )

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.probe is not None:
            self.shape_hook.remove()
            reading = self.probe.close()
            self.probe = None
            prices = None, None
            if self.weights is not None:
                try:
                    prices = self.weights.prices(model._muse_selective)
                finally:
                    self.weights.remove()
                    self.weights = None
            self.retained, self.price = adapt(model, args, reading, self.observed, prices)
            self.units = model._muse_eager.units
        elif self.steps == 3:
            if self.trial:
                self.trial[1].record()
                # A shorter or padded eager step cannot price a full unpadded replay.
                expected = (args.per_device_train_batch_size, args.max_length, True)
                mismatch = torch.tensor(
                    int(model._muse_step_layout != expected), device=next(model.parameters()).device
                )
                dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
                if mismatch.item():
                    logger.info("Muse decoder trial skipped after the eager batch layout changed")
                    self.trial = None
            if self.retained or self.units:
                before = self.units
                self.active = self._recheck(model, self.retained, self.price)
                if len(self.active) != len(self.retained) or before != self.units:
                    # A smaller budget invalidates the measured eager arm and its graph estimate.
                    self.trial = None
                self.retained = []
        elif self.steps == 4 and self.trial:
            self._capture_complete(model)
        elif self.steps == 5 and self.trial:
            self._finish_trial(model)
