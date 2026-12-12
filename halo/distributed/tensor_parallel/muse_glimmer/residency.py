"""Price the Muse decoder's FSDP2 units and checkpoint recomputations on the training stream."""

import logging
from dataclasses import dataclass

import torch

from halo.runtime.consensus import rank_min
from halo.runtime.dtensor import to_local

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Allocation:
    layers: int
    units: int = 0
    weight_bytes: int = 0
    saved_us: float = 0
    # Attention checkpoints promoted to fully retained layers.
    upgraded: int = 0


@dataclass(frozen=True)
class Prices:
    # Both lists start at the last decoder unit. The activation order matches apply_retention.
    weights: tuple[tuple[int, float], ...]
    recompute_us: tuple[float, ...]
    feedforward_us: tuple[float, ...] = ()

    def allocate(self, available, price, segment, *, full_price=0):
        """Enumerate every legal suffix. At the forward/backward boundary all retained bytes coexist."""
        # Upgrades use the same priority order as attention retention, only in eager mode.
        upgrades = len(self.feedforward_us) if full_price >= price and segment == 1 else 0
        best = Allocation(0)
        charge = 0
        saved = 0.0
        for units in range(len(self.weights) + 1):
            if units:
                size, wait = self.weights[units - 1]
                charge += size
                saved += wait
            if charge > available:
                break
            # For each number of whole layers, spend the remainder on attention.
            # A zero upgrade count includes the ordinary suffix and graph policies.
            limit = min(upgrades, (available - charge) // full_price) if upgrades else 0
            for whole in range(limit + 1):
                remaining = available - charge - whole * full_price
                count = min(len(self.recompute_us), whole + remaining // price)
                count -= count % segment
                gain = saved + sum(self.recompute_us[:count]) + sum(self.feedforward_us[:whole])
                if (gain, count) > (best.saved_us, best.layers):
                    best = Allocation(count, units, charge, gain, whole)
        return best


def set_residency(model, count):
    """Keep a suffix of whole decoder units until their ordinary FSDP2 post-backward hooks."""
    units = getattr(model, "_muse_fsdp_units", ())
    if not 0 <= count <= len(units):
        raise ValueError("Invalid number of resident Muse decoder units")
    layers = model.model.language_model.layers
    for i, unit in enumerate(units):
        # Paired layers share one FSDP state. Never recurse into other groups
        # or change gradient sync, post-backward resharding or optimizer parameters.
        layers[unit[0]].set_reshard_after_forward(i < len(units) - count, recurse=False)
    if units:
        logger.info("Muse resident suffix %d/%d FSDP units", count, len(units))


def _event():
    return torch.cuda.Event(enable_timing=True)


def _bracket(events, index, layers=()):
    # The two module hooks install tensor hooks on either side of FSDP2's
    # pre-backward hook. Only the compute stream's exposed wait and copy-out
    # enter the sample, not the duration of the whole prefetched collective.
    def attach(module, args, output):
        if layers:
            events[2] = sum(to_local(p).untyped_storage().nbytes() for layer in layers for p in layer.parameters())

        def mark(grad):
            events[index].record()

        if isinstance(output, torch.Tensor) and output.requires_grad:
            output.register_hook(mark)

    return attach


class ResidencyProbe:
    """One fully checkpointed, decoder-resharded step. Read all events after the step."""

    def __init__(self, model):
        self.layers = model.model.language_model.layers
        self.handles = []
        self.waits = []
        for unit in model._muse_fsdp_units:
            layers = [self.layers[i] for i in unit]
            events = [_event(), _event(), 0]
            self.waits.append(events)
            self.handles.append(layers[-1].register_forward_hook(_bracket(events, 0, layers), prepend=True))
            self.handles.append(layers[-1].register_forward_hook(_bracket(events, 1)))
        for layer in self.layers:
            layer._muse_recompute_events = (_event(), _event(), _event())

    def remove(self):
        for handle in self.handles:
            handle.remove()
        for layer in self.layers:
            del layer._muse_recompute_events

    def prices(self, selective):
        """COLLECTIVE. Charge the largest storage and credit only time exposed on every rank."""
        end = _event()
        end.record()
        end.synchronize()

        def ns(a, b):
            if not a.cuda_event or not b.cuda_event:
                return 0
            return max(0, round(a.elapsed_time(b) * 1e6))

        times = [layer._muse_recompute_events for layer in self.layers]
        values = rank_min(
            [-size for _, _, size in self.waits]
            + [ns(a, b) for a, b, _ in self.waits]
            + [ns(a, c) for a, _, c in times]
            + [ns(a, b) for a, b, _ in times]
            + [ns(b, c) for _, b, c in times]
        )
        n = len(self.waits)
        sizes, waits = values[:n], values[n : 2 * n]
        first = 2 * n + len(times)
        full = values[2 * n : first]
        if not all(sizes) or not all(full):
            logger.warning("Incomplete Muse decoder probe, retaining activations only")
            return None, None
        weights = tuple((-s, t / 1000) for s, t in zip(sizes, waits, strict=True))[::-1]
        graph = Prices(weights, tuple(t / 1000 for t in reversed(full)))
        if not selective:
            return graph, graph
        order = sorted(range(len(times)), key=lambda i: self.layers[i].self_attn.sliding_window is None)
        attention, feedforward = values[first : first + len(times)], values[first + len(times) :]
        eager = Prices(
            weights,
            tuple(attention[i] / 1000 for i in reversed(order)),
            tuple(feedforward[i] / 1000 for i in reversed(order)),
        )
        return eager, graph
