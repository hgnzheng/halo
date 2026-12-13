"""Schedule local AdamW updates on a side stream in decoder order.

The root waits for sharded parameters before FSDP2 starts its all-gathers. Each layer waits for its local
parameters before reading them. Call drain before reading state or overwriting gradients outside the forward pass.
"""

import logging

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from transformers import TrainerCallback

from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)


def forward_units(model: nn.Module, params) -> tuple[list[nn.Module], list[list[nn.Parameter]]]:
    """``params`` partitioned by the first forward unit that reads them; each parameter lands in exactly one unit."""
    base = base_transformers_model(model)
    backbone = backbone_with_layers(base)
    layers = list(decoder_layers(backbone) or ()) if backbone is not None else []
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    inside: dict[int, int] = {}
    for index, layer in enumerate(layers):
        for module in layer.modules():
            inside.setdefault(id(module), index + 1)
    if isinstance(head, nn.Module) and layers:
        for module in head.modules():
            inside.setdefault(id(module), len(layers))
    first: dict[int, int] = {}
    for module in model.modules():
        unit = inside.get(id(module), 0)
        for p in module.parameters(recurse=False):
            # A tied parameter is read first by its earliest reader.
            first[id(p)] = min(first.get(id(p), unit), unit)
    units: list[list[nn.Parameter]] = [[] for _ in range(len(layers) + 1)]
    seen: set[int] = set()
    for p in params:
        if id(p) in seen:
            raise ValueError("a parameter appears twice in the optimizer")
        seen.add(id(p))
        units[0 if isinstance(p, DTensor) else first.get(id(p), 0)].append(p)
    return layers, units


class UpdatePipeline:
    """Per-unit events on one side stream, waited for in each unit's forward pre-hook."""

    def __init__(self, model: nn.Module, params):
        self.layers, units = forward_units(model, params)
        self.unit = {id(p): index for index, unit in enumerate(units) for p in unit}
        self.units = len(units)
        self.side: torch.cuda.Stream | None = None
        self.pending: dict[int, torch.cuda.Event] = {}
        local = [sum((p.to_local() if isinstance(p, DTensor) else p).numel() for p in unit) for unit in units]
        # The overlap ceiling: elements updated under the next forward rather than before it.
        logger.info(
            "Pipelined AdamW: %d units, %d of %d local elements after unit 0", len(units), sum(local[1:]), sum(local)
        )
        # prepend: ahead of FSDP2's pre-forward (registered when the model was sharded) and any later unshard hook.
        model.register_forward_pre_hook(self._waiter(0), prepend=True)
        for index, layer in enumerate(self.layers):
            layer.register_forward_pre_hook(self._waiter(index + 1), prepend=True)
        model.register_state_dict_pre_hook(lambda *unused: self.drain())
        model.register_load_state_dict_pre_hook(lambda *unused: self.drain())

    def _waiter(self, unit: int):
        def wait(module, args):
            event = self.pending.get(unit)
            # A capture cannot wait for an outside event. The replay runs inside a later forward, which waits.
            if event is not None and not torch.cuda.is_current_stream_capturing():
                torch.cuda.current_stream().wait_event(event)
                del self.pending[unit]

        return wait

    def unit_of(self, p) -> int:
        return self.unit.get(id(p), 0)

    def group(self, updates, params) -> list[list]:
        """Each unit's share of ``updates`` (``updates[i]`` steps ``params[i]``), units in forward order."""
        units: list[list] = [[] for _ in range(self.units)]
        for update, p in zip(updates, params, strict=True):
            units[self.unit_of(p)].append(update)
        return units

    def launch(self, jobs, keep) -> None:
        """Run each ``(unit, job)`` in order on the side stream and record the unit's event (none for ``unit=None``,
        bookkeeping that only later launches read). ``keep`` lists the tensors the jobs read that the caller's stream
        may free next: gradients, the clip scale, the skip flag."""
        main = torch.cuda.current_stream()
        if self.side is None:
            self.side = torch.cuda.Stream(device=main.device)
        # Gradients, the clip scale, the skip flag, and the last backward's reads of these parameters.
        self.side.wait_stream(main)
        with torch.cuda.stream(self.side):
            for unit, job in jobs:
                if job() is None:
                    raise RuntimeError("a validated AdamW unit declined after earlier units launched")
                if unit is not None:
                    self.pending[unit] = self.side.record_event()
        # zero_grad(set_to_none=True) and the next step free these on the caller's stream.
        for t in keep:
            if t is not None:
                t.record_stream(self.side)

    def drain(self) -> None:
        """Order everything the caller's stream runs next after every launched update. No host wait."""
        if self.side is not None:
            torch.cuda.current_stream().wait_stream(self.side)
            self.pending.clear()


def drain_updates(optimizer) -> None:
    """:meth:`UpdatePipeline.drain` for ``optimizer`` or the optimizer an accelerate wrapper holds."""
    pipeline = getattr(getattr(optimizer, "optimizer", optimizer), "update_pipeline", None)
    if pipeline is not None:
        pipeline.drain()


class DrainUpdates(TrainerCallback):
    """Drain before evaluation, saving and the end of training. Forward pre-hooks already order every unit's next
    forward, and state-dict hooks every save; this keeps the last update inside the run."""

    def on_step_end(self, args, state, control, optimizer=None, **kwargs):
        if control.should_evaluate or control.should_save or control.should_training_stop:
            drain_updates(optimizer)

    def on_train_end(self, args, state, control, optimizer=None, **kwargs):
        drain_updates(optimizer)
