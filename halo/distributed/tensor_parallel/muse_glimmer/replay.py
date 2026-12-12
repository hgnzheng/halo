"""One forward and backward CUDA graph per decoder segment layout. Static buffers never alias live FSDP weights."""

import logging
from contextlib import contextmanager

import torch
from torch.autograd.function import once_differentiable

from halo.distributed.tensor_parallel.muse_glimmer.sequence_parallel import supports_replay_workload

logger = logging.getLogger(__name__)


def _copy(dest, src):
    if len(dest) != len(src):
        raise RuntimeError("Muse graph input count changed")
    if dest:
        torch._foreach_copy_(dest, src)


def _stage(graph, inputs, slab_version=None):
    # Only the trainable prefix uses the shared weight slab. Rotary tables
    # and document boundaries are private to a layout and common to its layers.
    n = len(graph.grads)
    # Every layout writes through the same views. Reuse the last forward's
    # inputs only until the next write to that slab, including a sibling layout.
    if slab_version == graph.inputs[1]._version:
        return slab_version
    if getattr(graph, "fresh", False):
        graph.fresh = False
        graph.positions = tuple((t, t._version) for t in inputs[n:])
        return graph.inputs[1]._version
    _copy(graph.inputs[:n], inputs[:n])
    positions = inputs[n:]
    previous = getattr(graph, "positions", ())
    if not positions or (
        len(previous) == len(positions)
        and all(t is old and t._version == version for t, (old, version) in zip(positions, previous, strict=True))
    ):
        return graph.inputs[1]._version
    _copy(graph.inputs[n:], positions)
    graph.positions = tuple((t, t._version) for t in positions)
    return graph.inputs[1]._version


def _snapshot(tensors):
    copies = tuple(torch.empty_like(t) for t in tensors)
    _copy(copies, tensors)
    return copies


class _Layer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, *inputs):
        ctx.graph = graph
        ctx.slab_version = _stage(graph, inputs)
        graph.forward_graph.replay()
        # Another layer may use this graph before this layer's backward.
        ctx.save_for_backward(*inputs, *_snapshot(graph.saved))
        return graph.output.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        graph = ctx.graph
        saved = ctx.saved_tensors
        n = len(graph.inputs)
        _stage(graph, saved[:n], ctx.slab_version)
        _copy(graph.saved, saved[n:])
        graph.dy.copy_(grad)
        graph.backward_graph.replay()
        return None, *_snapshot(graph.grads), *([None] * (len(graph.inputs) - len(graph.grads)))


class _Recompute(torch.autograd.Function):
    """Reuse the two graphs, but keep only checkpoint inputs across layers."""

    @staticmethod
    def forward(ctx, graph, *inputs):
        ctx.graph = graph
        ctx.save_for_backward(*inputs)
        ctx.slab_version = _stage(graph, inputs)
        graph.forward_graph.replay()
        return graph.output.clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        graph = ctx.graph
        _stage(graph, ctx.saved_tensors, ctx.slab_version)
        graph.dy.copy_(grad)
        graph.forward_graph.replay()
        graph.backward_graph.replay()
        return None, *_snapshot(graph.grads), *([None] * (len(graph.inputs) - len(graph.grads)))


def static_inputs(inputs, ngrad, shared=None):
    # Preserve separate parameter leaves. Adjacent matrix views also let the
    # column kernels read one packed operand without any per-replay cat.
    if shared is None:
        weights = inputs[1:ngrad]
        slab = inputs[0].new_empty(sum(t.numel() for t in weights))
        shared = tuple(
            v.view_as(w).detach().requires_grad_()
            for v, w in zip(slab.split([t.numel() for t in weights]), weights, strict=True)
        )
    with torch.no_grad():
        _copy(shared, inputs[1:ngrad])
    return (inputs[0].detach().clone().requires_grad_(), *shared, *(t.detach().clone() for t in inputs[ngrad:]))


class _Capture:
    def __init__(self, fn, inputs, ngrad, shared):
        self.signature = tuple((t.shape, t.dtype, t.device) for t in inputs)
        self.inputs = static_inputs(inputs, ngrad, shared)
        static = {t.untyped_storage().data_ptr() for t in self.inputs}
        saved = {}

        def pack(t):
            if t.is_cuda and t.untyped_storage().data_ptr() not in static:
                # FA2, norms and adjacent pointwise ops can save the same tensor more than once.
                key = t.data_ptr(), t.shape, t.stride(), t.dtype
                saved.setdefault(key, t.detach())
            return t.detach()

        self.dy = torch.zeros_like(inputs[0])
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        side = torch.cuda.Stream(device=inputs[0].device)
        current = torch.cuda.current_stream(inputs[0].device)
        side.wait_stream(current)
        with torch.cuda.stream(side), torch.enable_grad():
            # Warm the side stream's GEMM handles and both NCCL directions
            # before capture. The inputs are detached from the training graph.
            torch.autograd.grad(fn(*self.inputs), self.inputs[:ngrad], self.dy)
            with (
                torch.cuda.graph(self.forward_graph, stream=side),
                torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
            ):
                y = fn(*self.inputs)
            self.saved = tuple(saved.values())
            self.output = y.detach()
            with torch.cuda.graph(self.backward_graph, stream=side):
                self.grads = torch.autograd.grad(y, self.inputs[:ngrad], self.dy)
        current.wait_stream(side)
        # static_inputs already copied the invocation that triggered capture.
        self.fresh = True
        logger.info("Muse decoder graphs captured for %d tokens", inputs[0].shape[1])


class DecoderReplay:
    """Single-stream training with fixed unpadded batches. Both TP peers see identical lengths and attention layouts."""

    def __init__(self, length, batch=1):
        self.batch = batch
        self.length = length
        self.graphs = {}
        self.calls = 0
        self.stream = None
        self.pending = None
        self.in_decoder = False
        self.sealed = False
        self.varlen = None

    def storage_bytes(self, live_growth):
        """Include idle blocks held by private pools and static inputs outside them."""
        pools = {
            graph.pool()
            for capture in self.graphs.values()
            for graph in (capture.forward_graph, capture.backward_graph)
        }
        reserved = allocated = 0
        for pool in pools:
            for segment in torch.cuda.memory_snapshot(mempool_id=pool, include_traces=False):
                reserved += segment["total_size"]
                allocated += segment["allocated_size"]
        return reserved + max(0, live_growth - allocated)

    @contextmanager
    def segments(self):
        """Only a complete text forward may defer work to the next module."""
        if self.in_decoder:
            raise RuntimeError("Nested Muse decoder replay")
        self.in_decoder = True
        # A new batch may reuse the loader's buffers with different contents.
        for graph in self.graphs.values():
            graph.positions = ()
        try:
            yield
            if self.pending is not None:
                raise RuntimeError("Incomplete Muse decoder segment")
        finally:
            self.in_decoder = False
            self.pending = None

    def supports(self, x, weights, rotary, kw, *, auto_positions=False):
        # A dense multi-row FlashAttention call never inspects position IDs for packing.
        dense = (self.batch > 1 or auto_positions) and set(kw) <= {"use_cache"}
        single = self.batch == 1 and (
            set(kw) <= {"cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "use_cache"}
            and all(type(kw.get("max_length_" + k)) is int and kw["max_length_" + k] == self.length for k in "qk")
            and all(
                isinstance(t := kw.get("cu_seq_lens_" + k), torch.Tensor)
                and t.device == x.device
                and t.dtype == torch.int32
                and t.shape == (2,)
                for k in "qk"
            )
        )
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and supports_replay_workload(x.shape[0], self.length)
            and x.shape[:2] == (self.batch, self.length)
            and x.requires_grad
            and all(w.requires_grad and w.dtype == x.dtype for w in weights)
            and all(not t.requires_grad and t.dtype == x.dtype and t.shape[:2] == (1, self.length) for t in rotary)
            and (dense or single)
            and self.varlen in (None, single)
            and not kw.get("use_cache")
            and not torch.cuda.is_current_stream_capturing()
        )

    def pair(self, layer, fn, x, weights, rotary, kw):
        """COLLECTIVE. The first pre-hook gathered both layers. The second post-hook
        installs backward hooks on their common output. Never cross an FSDP unit.
        """
        window = layer.self_attn.sliding_window
        if self.pending is None:
            self.pending = (layer._muse_segment, fn, x, weights, rotary, window, layer.gradient_checkpointing)
            return x
        (unit, first, hidden, params, pos, previous, checkpoint), self.pending = self.pending, None
        if unit != layer._muse_segment or x is not hidden or layer.gradient_checkpointing != checkpoint:
            raise RuntimeError("Muse decoder layers must share a checkpoint policy and FSDP unit")
        n, r = len(params), len(pos)
        layout = (previous, r, window, len(rotary))
        if self.sealed:
            return self.run(layout, None, x, params + weights, pos + rotary, kw, recompute=checkpoint, layers=2)

        def segment(markers, value, tensors, rotations):
            value = first(markers, value, tensors[:n], rotations[:r])
            return fn(markers, value, tensors[n:], rotations[r:])

        return self.run(layout, segment, x, params + weights, pos + rotary, kw, recompute=checkpoint, layers=2)

    def run(self, window, fn, x, weights, rotary, kw, *, recompute=False, layers=1):
        stream = torch.cuda.current_stream(x.device)
        if self.stream is None:
            self.stream = stream
        elif stream != self.stream:
            raise RuntimeError("Muse decoder replay requires one training stream")
        key = window, len(rotary)
        self.varlen = "cu_seq_lens_q" in kw
        bounds = (kw["cu_seq_lens_q"], kw["cu_seq_lens_k"]) if self.varlen else ()
        inputs = (x, *weights, *rotary, *bounds)
        if key not in self.graphs:
            if self.sealed or len(self.graphs) >= 2:
                raise RuntimeError("Unexpected Muse graph layout after warmup or beyond the two-layout budget")
            n = len(weights)

            def run(hidden, *args):
                if not bounds:
                    return fn({}, hidden, args[:n], args[n:])
                markers = {
                    "cu_seq_lens_q": args[-2],
                    "cu_seq_lens_k": args[-1],
                    "max_length_q": self.length,
                    "max_length_k": self.length,
                }
                return fn(markers, hidden, args[:n], args[n:-2])

            other = next(iter(self.graphs.values()), None)
            shared = None if other is None else other.inputs[1 : n + 1]
            if shared is not None and tuple(t.shape for t in shared) != tuple(w.shape for w in weights):
                raise RuntimeError("Cannot share Muse graph storage across different decoder shapes")
            self.graphs[key] = _Capture(run, inputs, n + 1, shared)
        if self.graphs[key].signature != tuple((t.shape, t.dtype, t.device) for t in inputs):
            raise RuntimeError("Muse decoder graph input signature changed")
        self.calls += layers
        op = _Recompute if recompute else _Layer
        return op.apply(self.graphs[key], *inputs)
