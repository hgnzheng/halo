"""A bounded cache of tensor-only SSD graphs. All replays copy live inputs into owned buffers."""

import logging
from collections import OrderedDict
from contextvars import ContextVar

import torch

from halo.env import env_str

logger = logging.getLogger(__name__)
CHUNK = 128
MAX_BLOCK_BYTES = 1536 << 20
_graphs = OrderedDict()
# Packed batches can have the same flattened shape as a shorter single example.
training_shape = ContextVar("nemotron_training_shape", default=None)


profile_events = ContextVar("nemotron_sac_events", default=None)


def timed(name, fn, *args, **kwargs):
    events = profile_events.get()
    if events is None:
        return fn(*args, **kwargs)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn(*args, **kwargs)
    end.record()
    events.setdefault(name, []).append((start, end))
    return result


def run_island(fn, tensors, constants):
    x = tensors[0]
    if (
        env_str("HALO_NEMOTRON_GRAPH", "blocks") not in ("ssd", "blocks")
        or active_block.get() is not None
        or not x.is_cuda
        or not scan_shape(x.shape[:2])
        or torch.cuda.is_current_stream_capturing()
    ):
        return fn(*tensors, *constants)
    stream = torch.cuda.current_stream(x.device)
    key = (
        fn,
        x.device,
        stream.cuda_stream,
        constants,
        tuple(None if t is None else (t.shape, t.dtype, t.stride()) for t in tensors),
    )
    if key not in _graphs:
        # Compile and initialize all kernels eagerly before capture. A later call on
        # the same stream sees the warm-up complete in stream order.
        _graphs[key] = None
        if len(_graphs) > 6:
            _graphs.popitem(last=False)
        return fn(*tensors, *constants)
    _graphs.move_to_end(key)
    entry = _graphs[key]
    if entry is None:
        static = tuple(None if t is None else t.detach().clone() for t in tensors)
        graph = torch.cuda.CUDAGraph()
        capture_stream = torch.cuda.Stream(device=x.device)
        capture_stream.wait_stream(stream)
        with torch.cuda.graph(graph, stream=capture_stream, capture_error_mode="thread_local"):
            outputs = fn(*static, *constants)
        stream.wait_stream(capture_stream)
        for output in outputs:
            output.record_stream(stream)
        # The initial clones already contain the inputs for the first replay.
        _graphs[key] = (static, graph, outputs)
        logger.info("Nemotron SSD captured %s shape=%s", fn.__name__, tuple(x.shape))
    else:
        static, graph, outputs = entry
        for dest, source in zip(static, tensors, strict=True):
            if dest is not None:
                dest.copy_(source)
    graph.replay()
    # Each autograd consumer owns its result; subsequent layers overwrite the static buffers.
    return tuple(t.clone() for t in outputs)


# A full training graph owns its saved activations until backward. Never share that
# storage across layers, concurrent microbatches or two forwards of the same step.
active_block = ContextVar("nemotron_graph_block", default=None)


def graph_charge(kind, tokens):
    # Parameter copies and gradients in MiB, saved intermediates and scratch in KiB per token.
    fixed, variable = {"mamba": (176, 200), "attention": (112, 80), "expert": (96, 64)}[kind]
    return (fixed << 20) + (variable * tokens << 10)


def small_shape(shape):
    """Bound the largest mixer before profiling. The measured rank minimum funds the actual plan."""
    if len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
        return False
    batch, length = shape
    return length % CHUNK == 0 and graph_charge("mamba", batch * length) <= MAX_BLOCK_BYTES


def scan_shape(shape):
    return small_shape(shape) and shape == training_shape.get()


class BlockGraph:
    """One fixed-shape tensor function with private forward and backward graphs."""

    def __init__(self, shape):
        self.shape = shape
        self.ready = True
        self.pending = None
        self.key = None
        self.callable = None

    def run(self, fn, tensors, constants=()):
        x = tensors[0]
        if (
            not self.ready
            or not x.is_cuda
            or x.shape[:2] != self.shape
            or x.dtype != torch.bfloat16
            or not torch.is_grad_enabled()
            or not x.requires_grad
            or torch.cuda.get_device_capability(x.device) != (9, 0)
            or torch.cuda.is_current_stream_capturing()
            or any(t.device != x.device or type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors)
        ):
            return None
        amp = torch.is_autocast_enabled()
        key = (
            fn,
            constants,
            torch.cuda.current_stream(x.device).cuda_stream,
            amp,
            torch.get_autocast_dtype("cuda"),
            tuple((t.shape, t.dtype, t.stride(), t.requires_grad) for t in tensors),
        )
        if self.key is not None and self.key != key:
            return None
        self.ready = False
        if self.callable is None:
            # FSDP may swap storage at each unshard. All weights are arguments,
            # including the small biases and the decay vector.
            static = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in tensors)
            with torch.autocast("cuda", enabled=amp, cache_enabled=False):
                self.callable = torch.cuda.make_graphed_callables(
                    lambda *args: fn(*args, *constants), static, num_warmup_iters=1
                )
            self.key = key
            logger.info("Nemotron captured %s forward and backward for %s", fn.__name__, self.shape)
        return self.callable(*tensors)


def clear_graphs():
    _graphs.clear()
