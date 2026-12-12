"""Shared transpose storage for the native SM90 FP8 input-gradient GEMM."""

from collections import Counter, deque
from contextlib import ExitStack, contextmanager
from threading import Lock

import torch
import triton
import triton.language as tl

from halo.kernels.inkling_scaled_grouped import direct_input_grad, scaled_grouped_mm


@triton.jit
def expert_at(row, Ends, E: tl.constexpr, BE: tl.constexpr):
    e = tl.arange(0, BE)
    ends = tl.load(Ends + e, e < E, 2147483647)
    return tl.sum((ends <= row).to(tl.int32), 0)


@triton.jit
def _transpose_codes(X, Y, K: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    expert = tl.program_id(2).to(tl.int64) * K * N
    k = tl.program_id(1) * TILE + tl.arange(0, TILE)
    n = tl.program_id(0) * TILE + tl.arange(0, TILE)
    v = tl.load(X + expert + k[:, None] * N + n[None, :], (k[:, None] < K) & (n[None, :] < N), 0)
    tl.store(Y + expert + n[:, None] * K + k[None, :], tl.trans(v), (n[:, None] < N) & (k[None, :] < K))


def transpose_into(weight, dst):
    e, k, n = weight.shape
    if (
        dst.shape != (e, n, k)
        or weight.dtype != torch.float8_e4m3fn
        or dst.dtype != weight.dtype
        or dst.device != weight.device
        or not weight.is_contiguous()
        or not dst.is_contiguous()
    ):
        raise ValueError("expected contiguous FP8 source and transposed destination")
    tile = 64
    _transpose_codes[(triton.cdiv(n, tile), triton.cdiv(k, tile), e)](
        weight.view(torch.uint8), dst.view(torch.uint8), k, n, tile, num_warps=4
    )


class TransposeScratch:
    """One projection slot shared by all physical layers in one training session."""

    def __init__(self, weight):
        e, k, n = weight.shape
        self.codes = torch.empty((e, n, k), dtype=weight.dtype, device=weight.device)
        self.ones = torch.ones((e, n), dtype=torch.float32, device=weight.device)
        self.producer = torch.cuda.Stream(device=weight.device) if weight.is_cuda else None
        self.lock = Lock()
        self.submit_lock = Lock()
        self.released = torch.cuda.current_stream(weight.device).record_event() if weight.is_cuda else None
        self.consumer = None
        self.direct = False

    @contextmanager
    def lease(self):
        # Serialize eager calls on arbitrary streams and whole-graph replays.
        with self.lock:
            if self.producer is None:
                yield
                return
            stream = torch.cuda.current_stream(self.codes.device)
            stream.wait_event(self.released)
            try:
                yield
            finally:
                self.released.record(stream)

    def _prefetch(self):
        # Fork after the last CUTLASS reader. The next transpose may then run
        # during SwiGLU, attention or other work on the backward stream.
        if self.pending[0].data_ptr() in self.cached:
            return
        self.producer.wait_stream(self.consumer)
        with torch.cuda.stream(self.producer):
            transpose_into(self.pending[0], self.codes)
            self.ready = self.producer.record_event()

    @contextmanager
    def schedule(self, weights, cached=None):
        """Inside a lease, encode producer/consumer edges into this backward graph."""
        self.consumer = torch.cuda.current_stream(self.codes.device)
        self.cached = cached or {}
        self.pending = deque(weights)
        uses_producer = any(w.data_ptr() not in self.cached for w in self.pending)
        try:
            self._prefetch()
            yield
            if self.pending:
                raise RuntimeError("Backward did not consume every scheduled FP8 projection")
        finally:
            try:
                if uses_producer:
                    self.consumer.wait_stream(self.producer)
            finally:
                self.consumer = self.pending = self.ready = self.cached = None

    def _mm(self, q, scale, ends, codes=None):
        codes = self.codes if codes is None else codes
        return scaled_grouped_mm(q, codes.mT, scale, self.ones, ends)

    def project(self, q, weight, scale, ends):
        if self.direct:
            return direct_input_grad(q, weight, scale, ends)
        if self.consumer is not None:
            if torch.cuda.current_stream(weight.device) != self.consumer:
                raise RuntimeError("Scheduled FP8 backward changed CUDA streams")
            with self.submit_lock:
                return self._consume(q, weight, scale, ends)
        with self.lease():
            transpose_into(weight, self.codes)
            return self._mm(q, scale, ends)

    def _consume(self, q, weight, scale, ends):
        if not self.pending or self.pending[0].data_ptr() != weight.data_ptr():
            raise RuntimeError("FP8 backward visit differs from the transpose schedule")
        codes = self.cached.get(weight.data_ptr())
        if codes is None:
            self.consumer.wait_event(self.ready)
        out = self._mm(q, scale, ends, codes)
        self.pending.popleft()
        if self.pending:
            self._prefetch()
        return out


def backward_schedule(layers, visits):
    plans = {}
    for index in reversed(visits):
        experts = getattr(layers[index].mlp, "_halo_fp8_experts", None)
        if experts is not None:
            for bank in (experts.down, experts.gate):
                if bank is not None and bank.scratch is not None:
                    plans.setdefault(bank.scratch, []).append(bank.weight_dx)
    return plans


def cache_transposes(plans, *, budget):
    """Select immutable code transposes across both slots, recurrent banks first."""
    weights = [weight for sequence in plans.values() for weight in sequence]
    counts = Counter(w.data_ptr() for w in weights)
    unique = {w.data_ptr(): w for w in weights}
    cached = {}
    for key in sorted(unique, key=counts.get, reverse=True):
        w = unique[key]
        if budget is None or w.nbytes > budget:
            continue
        budget -= w.nbytes
        e, k, n = w.shape
        codes = w.new_empty((e, n, k))
        transpose_into(w, codes)
        cached[key] = codes
    return cached


@contextmanager
def scratch_leases(plans):
    with ExitStack() as stack:
        for scratch in plans:
            stack.enter_context(scratch.lease())
        yield


@contextmanager
def prefetch_backward(plans, cached=None):
    with ExitStack() as stack:
        for scratch, weights in plans.items():
            stack.enter_context(scratch.schedule(weights, cached))
        yield
