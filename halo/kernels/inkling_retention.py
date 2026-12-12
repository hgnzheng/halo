"""Measure checkpoint recomputation during warmup and allocate a fixed graph's activation tape."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from halo.hardware import DeviceCapabilities, physical_budget

MIB = 1 << 20
_active_visit = ContextVar("inkling_measured_visit", default=None)
_chunked = ContextVar("inkling_chunked_loss", default=False)


@contextmanager
def chunked_loss(enabled):
    """Advertise the actual loss path to the decoder after checking the frozen head and labels."""
    token = _chunked.set(enabled)
    try:
        yield
    finally:
        _chunked.reset(token)


def uses_chunked_loss():
    return _chunked.get()


@dataclass(frozen=True)
class Cost:
    live: int
    ms: float


# Visit 29 is the second full-attention block with messages. Both branches
# of the loop have already been compiled by the time backward reaches it.
PROBE_VISIT = 29


def estimate_visits(sample, tokens, sequence):
    """Estimate saved bytes from one heavy visit and the known Mini projection widths."""
    if not {"gate", "down", "region", "full"} <= sample.keys():
        raise ValueError("the Mini tape probe did not cover both expert projections")
    if tokens < sequence or sequence <= 0 or tokens % sequence:
        raise ValueError("expected complete sequences")
    rows = {}
    # 1024-token allocator deltas, rounded up to KiB/token. Four message
    # gates add 72 KiB/token. Full attention adds up to 23 KiB/token.
    excess = max(0, sample["full"].live - 306 * 1024 * tokens)
    gate, down = sample["gate"], sample["down"]
    region = sample["region"]
    # Python dispatch and JIT can dominate the probe. Bound its influence on
    # the relative value of recomputing non-expert ops vs caching projections.
    unit = max(0.001, gate.ms + down.ms)
    extra = min(2.0, max(0.5, (sample["full"].ms - region.ms) / unit))
    for visit in range(48):
        messages = 18 <= visit < 42
        full = visit % 6 == 5
        kib = 212 + 72 * messages + 23 * full
        attention = max(1.0, sequence / 1024) if full else 1.0
        gain = extra * unit * (0.75 + 0.25 * attention) * (1.0 if messages else 0.8)
        rows[visit] = {
            "full": Cost(tokens * kib * 1024 + excess, region.ms + gain),
            "region": region,
            "gate": gate,
            "down": down,
        }
    return rows


class WarmupVisits:
    def __init__(self, device, shape, representative=None):
        self.representative = representative
        self.device, self.shape = device, shape
        self.samples = {}

    @contextmanager
    def visit(self, index):
        if self.representative is not None and self.representative != index:
            yield
            return
        sample = self.samples.setdefault(index, {})
        token = _active_visit.set((self.device, sample))
        try:
            with measure_region("full"):
                yield
        finally:
            _active_visit.reset(token)

    def costs(self):
        if self.representative is None:
            torch.cuda.synchronize(self.device)
        else:
            self.samples[self.representative]["full"][2].synchronize()
        rows = {
            index: {key: Cost(live, start.elapsed_time(stop)) for key, (live, start, stop) in row.items()}
            for index, row in self.samples.items()
        }
        if self.representative is None:
            return rows
        return estimate_visits(rows[self.representative], self.shape[0] * self.shape[1], self.shape[1])


@contextmanager
def measure_region(name):
    active = _active_visit.get()
    if active is None:
        yield
        return
    device, sample = active
    stream = torch.cuda.current_stream(device)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    allocated = torch.cuda.memory_allocated(device)
    start.record(stream)
    yield
    stop.record(stream)
    sample[name] = (max(0, torch.cuda.memory_allocated(device) - allocated), start, stop)


def measuring():
    return _active_visit.get() is not None


def options(row, gate_bytes, down_bytes, hybrid):
    """(Policy, estimated incremental live bytes, recompute milliseconds avoided)."""
    whole, experts = row["full"], row["region"]
    gate, down = row["gate"], row["down"]
    nonexpert = max(0, whole.live - experts.live)
    nonexpert_ms = max(0.0, whole.ms - experts.ms)
    choices = [
        ("checkpoint", 0, 0.0),
        ("gate", gate_bytes, gate.ms),
        ("experts", gate_bytes + down_bytes, gate.ms + down.ms),
        ("selective", nonexpert, nonexpert_ms),
    ]
    if hybrid:
        choices.append(("hybrid", nonexpert + gate_bytes, nonexpert_ms + gate.ms))
    choices.append(("full", whole.live, whole.ms))
    return choices


def choose_tapes(rows, eligible, budget, gate_bytes, down_bytes, hybrid=True):
    """Multiple-choice knapsack. Round each cost up so a selected tape never exceeds budget."""
    quantum = 16 * MIB
    capacity = max(0, budget) // quantum
    states = {0: (0.0, ())}
    for index in sorted(eligible):
        candidates = options(rows[index], gate_bytes, down_bytes, hybrid)
        next_states = {}
        for used, (value, path) in states.items():
            for mode, cost, gain in candidates:
                size = used + (cost + quantum - 1) // quantum
                if size > capacity:
                    continue
                score = value + gain
                if size not in next_states or score > next_states[size][0]:
                    next_states[size] = (score, (*path, mode))
        # A more expensive state scoring no higher cannot improve any later selection.
        states = {}
        best = -1.0
        for used in sorted(next_states):
            if next_states[used][0] > best:
                states[used] = next_states[used]
                best = next_states[used][0]
    used, (_, path) = max(states.items(), key=lambda item: item[1][0])
    return dict(zip(sorted(eligible), path, strict=True)), used * quantum


def capture_plans(rows, allowed, budget, gate_bytes, down_bytes, *, hybrid, cache_enabled=True, recurrent_bytes=0):
    """Reserve the loss working set upstream. Never speculate beyond the available bytes, even on a larger GPU."""
    if not allowed or budget <= 0:
        yield {}, 0
        return
    full = {v: "full" for v in allowed}
    full_bytes = sum(rows[v]["full"].live for v in allowed)
    tried = set()

    def variants(plan, spare):
        key = tuple(sorted((v, mode) for v, mode in plan.items() if mode != "checkpoint"))
        for cache in dict.fromkeys((spare if cache_enabled else 0, 0)):
            if (key, cache) not in tried:
                tried.add((key, cache))
                yield plan, cache

    # If the second orientation was not installed at load time, save space
    # for the twelve recurrent layers before filling the budget with tapes.
    # Keep at least half for activations on memory-constrained devices.
    def available(limit):
        return limit - min(limit // 2, recurrent_bytes) if cache_enabled else limit

    if full_bytes <= available(budget):
        yield from variants(full, budget - full_bytes)
    # Measured byte deltas exclude allocator fragmentation and graph-private temporaries.
    # Retry smaller plans only when capture, replay parity or the actual loss reserve fails.
    for fraction in (1.0, 0.7, 0.35):
        limit = int(budget * fraction)
        plan, used = choose_tapes(rows, allowed, available(limit), gate_bytes, down_bytes, hybrid)
        yield from variants(plan, max(0, limit - used))
    yield from variants({}, 0)


def is_capture_unavailable(exc):
    return any(
        s in str(exc).lower()
        for s in (
            "operation not permitted when stream is capturing",
            "capture is underway",
            "operation failed due to a previous error during capture",
        )
    )


def tape_budget(device, peak, head_bytes):
    """Price graph tapes against the larger of the observed peak and live tensors plus the next head."""
    caps = DeviceCapabilities.probe(device)
    reserved = torch.cuda.memory_reserved(device)
    inactive = torch.cuda.memory_stats(device).get("inactive_split_bytes.all.current", 0)
    limit = int(caps.total_bytes * torch.cuda.get_per_process_memory_fraction(device))
    # A private CUDA graph pool cannot use idle fragments inside partially active segments.
    physical = physical_budget(caps.free_bytes + reserved, caps.total_bytes)
    capacity = min(limit, physical) - inactive
    baseline = max(peak, torch.cuda.max_memory_allocated(device), torch.cuda.memory_allocated(device) + head_bytes)
    return max(0, capacity - baseline)


def head_tile_rows(tokens, static):
    """Limit padding waste on short sequences while keeping the vocabulary workspace bounded."""
    return min(tokens, 512 if static or tokens > 2048 else 256)


def head_reserve(tokens, vocab, chunked, static):
    """Budget the projection, capped logits, and loss workspace outside the decoder graph."""
    rows = head_tile_rows(tokens, static) if chunked else tokens
    return rows * vocab * 18
