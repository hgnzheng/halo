"""Bounded CUDA graphs shared by Gemma layers of equal geometry."""

from math import prod

import torch

from halo.runtime.device_caps import memory_snapshot

_MAX_SLOTS = 2
GRAPH_BUDGET = 704 * 2**20


class _DenseGraph:
    def __init__(self, op, inputs):
        # FSDP can refill a weight without advancing its version. Own the static
        # buffers and refresh every input, including weights, on every replay.
        self.inputs = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in inputs)
        torch._foreach_copy_(self.inputs, inputs)
        self.pending = None
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=inputs[0].device)
        replay_stream = torch.cuda.current_stream(inputs[0].device)
        self.owner = replay_stream
        stream.wait_stream(replay_stream)
        try:
            with torch.cuda.stream(stream):
                op(*self.inputs)  # Warm cuBLAS and Triton before capture.
                # torch.cuda.graph.__enter__ synchronizes the entire device and empties the allocator cache.
                self.graph.capture_begin(capture_error_mode="thread_local")
                try:
                    self.outputs = op(*self.inputs)
                finally:
                    self.graph.capture_end()
        finally:
            replay_stream.wait_stream(stream)
        # Only persistent capture buffers cross streams here, once per slot.
        for out in self.outputs:
            out.record_stream(replay_stream)

    def start(self, inputs, side):
        # Stage live FSDP tensors on their owner stream. Only private graph buffers cross streams.
        torch._foreach_copy_(self.inputs, inputs)
        current = torch.cuda.current_stream(inputs[0].device)
        side.wait_stream(current)
        try:
            with torch.cuda.stream(side):
                self.graph.replay()
                self.pending = side.record_event()
        except BaseException:
            current.wait_stream(side)
            raise
        return self.pending

    def finish(self, event=None):
        # An abandoned backward can leave a launch pending. Drain it before reusing the slot.
        pending, self.pending = self.pending, None
        if pending is not None:
            self.owner.wait_event(pending)
            if event is pending:
                return self.copy_outputs()
        return None

    def replay(self, inputs, live=None):
        self.finish()
        if inputs is not None:
            torch._foreach_copy_(self.inputs, inputs)
        self.graph.replay()
        return self.copy_outputs(live)

    def copy_outputs(self, live=None):
        # The next layer overwrites the same slots before backward consumes these results.
        if live is None:
            live = tuple(torch.empty_like(output) for output in self.outputs)
        torch._foreach_copy_(live, self.outputs)
        return live


class DenseGraphPool:
    """One batch geometry per model. Stop capturing if batches alternate or allocator pressure rises."""

    def __init__(self):
        self._slots = {}
        self.byte_budget = GRAPH_BUDGET
        self.branch_backward = False
        self._batch_shape = None
        self._disabled = False
        self._charged = 0
        self.replays = 0
        self.captures = 0
        self.capture_ceiling = None

    @staticmethod
    def supports_shape(shape, budget=GRAPH_BUDGET):
        if len(shape) not in (2, 3) or min(shape) <= 0:
            return False
        # Estimate both GeGLU graphs with the same factor of three as run().
        # Each takes three weights. The other inputs are x, dy and the gate/up pair.
        rows, hidden = prod(shape[:-1]), shape[-1]
        intermediate = 2112
        elements = 6 * hidden * intermediate + rows * (3 * hidden + 2 * intermediate)
        return 3 * 2 * elements <= budget

    def admits(self, shape):
        return not self._disabled and self.supports_shape(shape, self.byte_budget)

    def drain(self):
        # A failed routed backward may skip the dense consumer entirely.
        for slot in self._slots.values():
            if getattr(slot, "pending", None) is not None:
                slot.finish()

    def _disable(self):
        self.drain()
        self._slots.clear()
        self._charged = 0
        self._disabled = True

    def for_shape(self, shape):
        if self._disabled:
            return None
        batch_shape = tuple(shape[:-1])
        if self._batch_shape is None:
            self._batch_shape = batch_shape
        if not self.admits(shape) or self._batch_shape != batch_shape:
            self._disable()
            return None
        return self

    @staticmethod
    def _key(op, inputs):
        device = inputs[0].device
        stream = torch.cuda.current_stream(device)
        return op, device, stream.cuda_stream, tuple((x.shape, x.dtype) for x in inputs)

    def start_backward(self, op, side, *inputs):
        if self._disabled or torch.cuda.is_current_stream_capturing():
            return None
        slot = self._slots.get(self._key(op, inputs))
        if slot is not None and slot.pending is None:
            try:
                event = slot.start(inputs, side)
            except torch.OutOfMemoryError:
                self._disable()
                return None
            if getattr(self, "counts", None) is not None:
                self.counts["parallel_backward"] += 1
            return event
        return None

    def run(self, op, *inputs, live=None, event=None):
        def eager():
            if live is None:
                return op(*inputs)
            return op(*inputs, live=live)

        if self._disabled or self._batch_shape is None or torch.cuda.is_current_stream_capturing():
            return eager()
        device = inputs[0].device
        key = self._key(op, inputs)
        slot = self._slots.get(key)
        if slot is None:
            # Allow two more input sets for outputs and intermediate activations.
            # CUDA library workspaces and allocator rounding are separate.
            charge = 3 * sum(x.nbytes for x in inputs)
            if len(self._slots) >= _MAX_SLOTS + int(self.branch_backward) or self._charged + charge > self.byte_budget:
                return eager()
            before = torch.cuda.memory_reserved(device)
            ceiling = memory_snapshot().ceiling
            if self.capture_ceiling is not None:
                ceiling = min(ceiling, self.capture_ceiling)
            if before + charge > ceiling:
                self._disable()
                return eager()
            try:
                slot = _DenseGraph(op, inputs)
            except RuntimeError as error:
                if not isinstance(error, torch.OutOfMemoryError) and "capture was invalidated" not in str(error).lower():
                    raise
                self._disable()
            # Leave the exception scope before allocating the eager result.
            if self._disabled:
                return eager()
            # Charge unexpected graph-pool growth too, including allocator rounding
            # and side-stream workspaces. Never try the same oversized capture again.
            after = torch.cuda.memory_reserved(device)
            charge = max(charge, after - before)
            if self._charged + charge > self.byte_budget or after > ceiling:
                self._disable()
                del slot
                return eager()
            self._slots[key] = slot
            self.captures += 1
            self._charged += charge
            refresh = None  # Already copied during warmup.
        else:
            refresh = inputs
        try:
            result = slot.finish(event) if event is not None else None
            if result is None:
                result = slot.replay(refresh, live)
        except torch.OutOfMemoryError:
            # The first capture already copied its inputs. Retry with the original tensors.
            self._disable()
            del slot
        if self._disabled:
            return eager()
        self.replays += 1
        return result
