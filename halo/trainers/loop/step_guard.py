"""Non-finite optimizer steps are never applied, since one NaN or inf reaches every weight. The verdict comes off the
all-reduced global gradient norm, so every rank reaches the same one. Non-finite weights or too long a streak raise
everywhere."""

import functools
import logging
import math
import types
import weakref

import torch
from accelerate.optimizer import AcceleratedOptimizer

from halo.configs.script_arguments import DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
from halo.distributed.fsdp import reshard_fsdp2_modules
from halo.env import env_flag
from halo.log import KEY_PREVIEW_COUNT
from halo.optimizers.step_skip import DeviceStepSkipMixin
from halo.runtime.consensus import rank_min, reject_across_ranks
from halo.runtime.dtensor import materialize_dtensor, to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def _stepped_optimizer(optimizer):
    """The optimizer inside accelerate's ``AcceleratedOptimizer``, which steps it."""
    return getattr(optimizer, "optimizer", optimizer)


def _uses_fused_adamw(optimizer) -> bool:
    # PyTorch consumes found_inf only in its fused implementation. Leave AMP's flag to the scaler.
    return (
        type(optimizer) is torch.optim.AdamW
        and not hasattr(optimizer, "found_inf")
        and all(group["fused"] for group in optimizer.param_groups)
    )


class _FusedAdamWStep:
    """PyTorch rolls back the step tensors itself. Undo lazy state creation on a skipped first update."""

    def __init__(self, optimizer):
        self.optimizer = optimizer
        self.fresh = [
            (p, p in optimizer.state)
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None and not optimizer.state.get(p)
        ]

    def settle_step(self, skipped: bool) -> None:
        if skipped:
            for p, existed in self.fresh:
                if existed:
                    self.optimizer.state[p].clear()
                else:
                    self.optimizer.state.pop(p, None)


class NonFiniteStepGuardMixin:
    _max_consecutive_nonfinite_steps = DEFAULT_MAX_CONSECUTIVE_NONFINITE_STEPS
    # The verdict on the step about to be taken: a host skip, or (step, device flag) for a toolkit optimizer.
    _skip_next_optimizer_step = False
    _adamw_found_inf: torch.Tensor | None = None
    _device_skip: tuple[int, torch.Tensor] | None = None
    # (step, optimizer) of the step an optimizer took under a device flag the host has not read yet.
    _unread_verdict: tuple[int, DeviceStepSkipMixin | _FusedAdamWStep] | None = None
    # A single logged step keeps its norm on the device. Longer windows use a pinned copy and event.
    _verdict_norm: torch.Tensor | None = None
    _verdict_copied: torch.cuda.Event | None = None
    _deferred_window = None
    _nonfinite_streak = 0
    _nonfinite_steps_skipped = 0
    # Skipped steps of the training run and of its logging window: transformers divides the run's and a window's
    # loss by every step, while only the applied ones add to it.
    _run_steps_skipped = 0
    _window_steps_skipped = 0
    # What the logged window's loss is multiplied by to divide it by its applied steps alone.
    _window_loss_scale = 1.0

    def _install_nonfinite_step_skip(self) -> None:
        """Installed once, over whatever ``step`` is then: a method bound to the optimizer, the shape the LR scheduler
        re-wraps (it reads ``step.__func__``), or the step of a scheduler built ahead of ``create_optimizer``, keeping
        its marker."""
        optimizer = _stepped_optimizer(self.optimizer)
        if getattr(optimizer, "_nonfinite_step_skip_installed", False):
            return
        current = optimizer.step
        trainer_ref = weakref.ref(self)

        def guarded_step(opt, fn, *args, **kwargs):
            trainer = trainer_ref()
            if trainer is None:
                return fn(*args, **kwargs)
            if trainer._hand_over_verdict(opt):
                # A scheduler built before this guard would otherwise warn on its next step.
                opt._opt_called = True
                return None
            if type(opt) is torch.optim.AdamW and trainer._adamw_found_inf is not None:
                opt.found_inf, trainer._adamw_found_inf = trainer._adamw_found_inf, None
                try:
                    return fn(*args, **kwargs)
                finally:
                    del opt.found_inf
            return fn(*args, **kwargs)

        if isinstance(current, types.MethodType):
            stock_step = current.__func__

            def step(opt, *args, **kwargs):
                return guarded_step(opt, stock_step, opt, *args, **kwargs)

            optimizer.step = types.MethodType(step, optimizer)
        else:
            optimizer_ref = weakref.ref(optimizer)

            @functools.wraps(current)
            def step(*args, **kwargs):
                return guarded_step(optimizer_ref(), current, *args, **kwargs)

            optimizer.step = step
        optimizer._nonfinite_step_skip_installed = True

    def _hand_over_verdict(self, optimizer) -> bool:
        """True when the host skips the step. A non-finite step returns HF's loss accumulator to its pre-step value; a
        host skip also drops state the optimizer deferred (AdamWBF16's clip scale). The zero-LR step that materializes
        state always steps."""
        if getattr(self, "_materializing_optimizer_state", False):
            return False
        if self._device_skip is not None:
            (step, flag), self._device_skip = self._device_skip, None
            if type(optimizer) is torch.optim.AdamW:
                self._adamw_found_inf = flag.float()
                optimizer = _FusedAdamWStep(optimizer)
            else:
                optimizer.skip_next_step_if(flag)
            torch.where(flag, self._tr_loss_before_step, self._tr_loss, out=self._tr_loss)
            if self._deferred_window is None:
                self._unread_verdict = (step, optimizer)
            return False
        if not self._skip_next_optimizer_step:
            return False
        self._skip_next_optimizer_step = False
        optimizer.zero_grad(set_to_none=True)
        self._tr_loss.copy_(self._tr_loss_before_step)
        return True

    def _get_grad_norm(self, model, grad_norm=None):
        """HF's pre-step gradient norm, plus the verdict the step reads. A loss scaler on accelerate's wrapper (fp16)
        owns overflow steps, skipping them and lowering its scale, so no verdict is taken."""
        # With one log per step there is no second update to speculate about. In particular, do
        # not negotiate a multi-step window across ranks just to drain it at this step's log.
        per_step = (
            getattr(self.state, "logging_steps", None) == 1
            and getattr(getattr(self, "args", None), "logging_strategy", None) == "steps"
        )
        if (
            per_step
            and self._unread_verdict is None
            and getattr(self, "_deferred_window", None) is None
            and type(grad_norm) is torch.Tensor
            and grad_norm.ndim == 0
            and grad_norm.dtype == torch.float32
            and not grad_norm.requires_grad
            and grad_norm.device == self._tr_loss.device
            and not (isinstance(self.optimizer, AcceleratedOptimizer) and self.optimizer.scaler is not None)
        ):
            target = _stepped_optimizer(self.optimizer)
            if isinstance(target, DeviceStepSkipMixin) or _uses_fused_adamw(target):
                self._verdict_norm = grad_norm
                self._verdict_copied = None
                self._device_skip = (self.state.global_step + 1, ~torch.isfinite(self._verdict_norm))
                return grad_norm
        grad_norm = super()._get_grad_norm(model, grad_norm=grad_norm)
        optimizer = _stepped_optimizer(self.optimizer)
        scaled = isinstance(self.optimizer, AcceleratedOptimizer) and self.optimizer.scaler is not None
        eligible = (
            # Window negotiation is collective. A local scalar layout must never
            # send only a subset of ranks through rank_min on a per-step log.
            not per_step and not scaled and isinstance(grad_norm, torch.Tensor) and grad_norm.is_cuda
            and hasattr(optimizer, "begin_step_window") and env_flag("HALO_OPT_HF_DEFER_METRICS")
        )
        if self._deferred_window is not None:
            owner, window = self._deferred_window
            if (not eligible or owner is not optimizer or len(window.norms) >= window.capacity
                    or optimizer._step_window is not window):
                self._settle_device_verdict()
        if self._unread_verdict is not None:
            self._settle_device_verdict()
        if eligible:
            norm = materialize_dtensor(grad_norm).detach().float().reshape(())
            if self._deferred_window is None:
                window = optimizer.begin_step_window(norm, self._nonfinite_streak, self._max_consecutive_nonfinite_steps)
                # Agree once at the start of each window. All ranks must diagnose a
                # non-finite norm at the same boundary, even with uneven shards.
                if rank_min([int(window is not None)])[0]:
                    self._deferred_window = optimizer, window
                else:
                    optimizer._step_window = None
            if self._deferred_window is not None:
                step = self.state.global_step + 1
                self._device_skip = step, self._deferred_window[1].stage(step, norm)
                return grad_norm
        if scaled:
            return grad_norm
        step = self.state.global_step + 1
        # Outside the single-step policy preserve PyTorch AdamW's immediate failure boundary.
        if isinstance(grad_norm, torch.Tensor) and isinstance(optimizer, DeviceStepSkipMixin):
            self._device_skip = (step, self._copy_norm_to_host(grad_norm))
        else:
            norm = float(materialize_dtensor(grad_norm)) if isinstance(grad_norm, torch.Tensor) else float(grad_norm)
            self._skip_next_optimizer_step = not self._record_verdict(step, norm)
        return grad_norm

    def _copy_norm_to_host(self, grad_norm: torch.Tensor) -> torch.Tensor:
        """Start the non-blocking copy of ``grad_norm`` to host memory; return the device flag of a non-finite one."""
        norm = materialize_dtensor(grad_norm).detach().float()
        # torch's clip returns a CPU zero on a step where no parameter holds a gradient: a mixed image run's text batch.
        if not norm.is_cuda:
            norm = norm.to(self._tr_loss.device)
        if self._verdict_norm is None or self._verdict_norm.is_cuda:
            self._verdict_norm = torch.empty((), dtype=torch.float32, pin_memory=norm.is_cuda)
            self._verdict_copied = torch.cuda.Event() if norm.is_cuda else None
        self._verdict_norm.copy_(norm, non_blocking=True)
        if self._verdict_copied is not None:
            self._verdict_copied.record(torch.cuda.current_stream(norm.device))
        return torch.isfinite(norm).logical_not_()

    def _settle_device_verdict(self) -> float | None:
        """COLLECTIVE on a non-finite norm. The optimizer rolls back its bookkeeping where the flag skipped the step,
        then the guard counts, warns or raises."""
        if self._deferred_window is not None:
            (optimizer, window), self._deferred_window = self._deferred_window, None
            optimizer._step_window = None
            for step, norm in window.finish(optimizer.state):
                self._record_verdict(step, norm)
        if self._unread_verdict is None:
            return
        (step, optimizer), self._unread_verdict = self._unread_verdict, None
        if self._verdict_copied is not None:
            self._verdict_copied.synchronize()
        norm = float(self._verdict_norm)
        optimizer.settle_step(skipped=not math.isfinite(norm))
        if self._verdict_copied is None:
            self._verdict_norm = None
        self._record_verdict(step, norm)
        return norm

    def _record_verdict(self, step: int, norm: float) -> bool:
        """COLLECTIVE on a non-finite ``norm``. Whether ``step`` may be applied; counts, warns or raises on one that
        may not."""
        if math.isfinite(norm):
            self._nonfinite_streak = 0
            return True
        self._raise_on_nonfinite_weights(step)
        self._nonfinite_streak += 1
        self._nonfinite_steps_skipped += 1
        self._run_steps_skipped += 1
        self._window_steps_skipped += 1
        limit = self._max_consecutive_nonfinite_steps
        if self._nonfinite_streak > limit:
            first = step - self._nonfinite_streak + 1
            raise RuntimeError(
                f"Optimizer steps {first}-{step}: {self._nonfinite_streak} consecutive steps had a non-finite "
                f"global gradient norm (last: {norm}), past max_consecutive_nonfinite_steps={limit}. None was "
                f"applied, so the weights are those after step {first - 1}. Gradients that stay non-finite point "
                f"at the model or the data, not at one batch: find the cause and resume from the last checkpoint."
            )
        if is_global_main_process():
            logger.warning(
                f"Optimizer step {step}: the global gradient norm is {norm}; the update is skipped (weights and "
                f"optimizer moments unchanged, the step's gradients discarded). Non-finite steps: "
                f"{self._nonfinite_streak} in a row (limit {limit}), {self._nonfinite_steps_skipped} since launch."
            )
        return False

    def _raise_on_nonfinite_weights(self, step: int) -> None:
        """COLLECTIVE. Raise on every rank when any rank holds a non-finite parameter; runs only on a non-finite
        step."""
        reshard_fsdp2_modules(self.model)
        named = [(name, to_local(param.detach())) for name, param in self.model.named_parameters()]
        finite = torch.stack([torch.isfinite(shard).all() for _, shard in named]).tolist() if named else []
        bad = [name for (name, _), ok in zip(named, finite, strict=True) if not ok]
        reason = None
        if bad:
            shown = ", ".join(bad[:KEY_PREVIEW_COUNT])
            more = f" and {len(bad) - KEY_PREVIEW_COUNT} more" if len(bad) > KEY_PREVIEW_COUNT else ""
            reason = (
                f"{len(bad)} parameter(s) already hold NaN/inf before the update: {shown}{more}. Skipping the "
                f"step cannot repair them, since they went bad before this step's gradients. Resume from the last "
                f"checkpoint."
            )
        reject_across_ranks(reason, f"The finite-weights check at optimizer step {step}")

    def _init_training_state(self, *args, **kwargs):
        """Settle a verdict an earlier run left when it raised, ahead of any optimizer-state load, and count skipped
        steps from zero, as transformers restarts its accumulators."""
        self._settle_device_verdict()
        self._run_steps_skipped = self._window_steps_skipped = 0
        return super()._init_training_state(*args, **kwargs)

    def get_batch_samples(self, epoch_iterator, *args, **kwargs):
        """Fetched ahead of the step's micro-batches, so the loss accumulator here is the value a skip restores. Every
        trainer's train loop draws its window here, so the fetches are timed for the data-wait metric through
        ``TokenMetricsMixin.time_batch_fetches``, which the host class must also carry."""
        previous = getattr(self, "_tr_loss_before_step", None)
        loss = self._tr_loss
        if previous is None or previous.device != loss.device or previous.dtype != loss.dtype or previous.shape != loss.shape:
            self._tr_loss_before_step = loss.clone()
        else:
            previous.copy_(loss)
        return super().get_batch_samples(self.time_batch_fetches(epoch_iterator), *args, **kwargs)

    def _maybe_log_save_evaluate(self, tr_loss, *args, **kwargs):
        """Settle the unread verdict first, so a log reports it and a checkpoint's optimizer state counts applied steps
        only. A window's loss is over its applied steps, NaN at none."""
        control = self.control
        if control.should_log or control.should_evaluate or control.should_save:
            pending = self._verdict_norm
            value = self._settle_device_verdict()
            # Trainer would otherwise call item() again on the same scalar.
            if value is not None and args and args[0] is pending:
                args = (value, *args[1:])
        window = self.state.global_step - self._globalstep_last_logged
        applied = window - self._window_steps_skipped
        self._window_loss_scale = window / applied if applied else math.nan
        super()._maybe_log_save_evaluate(tr_loss, *args, **kwargs)
        self._window_loss_scale = 1.0
        if self._globalstep_last_logged == self.state.global_step:
            self._window_steps_skipped = 0

    def log(self, logs: dict[str, float], start_time: float | None = None):
        if "loss" in logs:
            logs["loss"] *= self._window_loss_scale
            if self._nonfinite_steps_skipped:
                logs["nonfinite_steps_skipped"] = self._nonfinite_steps_skipped
        super().log(logs, start_time)

    def _finalize_training(self, *args, **kwargs):
        """Read the last step's verdict, so a final non-finite step is reported; ``train_loss`` is over applied steps,
        NaN at none."""
        self._settle_device_verdict()
        if self._run_steps_skipped:
            steps = self.state.global_step - self._initial_global_step
            applied = steps - self._run_steps_skipped
            scale = steps / applied if applied else math.nan
            self._tr_loss.mul_(scale)
            self._total_loss_scalar *= scale
        return super()._finalize_training(*args, **kwargs)
