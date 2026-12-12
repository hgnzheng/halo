"""One pair of CUDA graphs per attention geometry, shared across GPT-OSS blocks."""

import logging
from threading import RLock

import torch
from torch.autograd.function import once_differentiable

from halo.kernels.gpt_oss_attention import QKV_WIDTHS
from halo.runtime.device_caps import memory_snapshot

logger = logging.getLogger(__name__)
_capture_lock = RLock()


def _split(x, weight, bias, out_weight, out_bias):
    return (x, *weight.split(QKV_WIDTHS), *bias.split(QKV_WIDTHS), out_weight, out_bias)


def _copy(destinations, sources):
    # Mixing offset/normalizer metadata and BF16 in one foreach falls back to serial copies.
    dst, src = [], []
    for target, source in zip(destinations, sources, strict=True):
        if target.dtype == torch.bfloat16 and source.is_contiguous():
            dst.append(target)
            src.append(source)
        else:
            target.copy_(source)
    if dst:
        torch._foreach_copy_(dst, src)


def _owned(tensors):
    # Copies must outlive a subsequent replay, including other layers with identical shapes.
    copies = tuple(torch.empty_like(t) for t in tensors)
    _copy(copies, tensors)
    return copies


class _Saved:
    """Hold the forward buffers that the captured backward reads, excluding staged inputs."""

    def __init__(self, inputs):
        self.inputs = {x.untyped_storage().data_ptr() for x in inputs}
        self.buffers = {}

    def pack(self, tensor):
        alias = tensor.detach()
        # FlashAttention's output and the output projection's flattened input alias each other.
        if tensor.untyped_storage().data_ptr() not in self.inputs:
            key = (alias.data_ptr(), alias.numel(), alias.dtype)
            self.buffers[key] = alias
        return alias


class _Pair:
    def __init__(self, body, args):
        x, qw, kw, vw, qb, kb, vb, ow, ob, *tables = args
        # Never capture live FSDP parameter storage. Views into packed buffers allow a single
        # grouped copy to refresh all weights on every forward and backward.
        trainable = (
            x.detach().clone(),
            torch.cat((qw, kw, vw)),
            torch.cat((qb, kb, vb)),
            ow.detach().clone(),
            ob.detach().clone(),
        )
        tables = tuple(t.detach().clone() for t in tables)
        self.inputs = tuple(t.detach() for t in _split(*trainable)) + tables
        for tensor in trainable:
            tensor.requires_grad_()
        saved = _Saved(self.inputs)
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            with torch.cuda.stream(stream):
                warm = body(*trainable, *tables)
                torch.autograd.grad(warm, trainable, torch.ones_like(warm))
                del warm
            # Separate pools permit any order of forwards and backwards. Snapshot exactly the
            # tensors saved by autograd, including FA2's normalizer and RNG state.
            with (
                torch.cuda.graph(self.forward_graph, stream=stream, capture_error_mode="thread_local"),
                torch.autograd.graph.saved_tensors_hooks(saved.pack, lambda t: t),
            ):
                output = body(*trainable, *tables)
            self.dy = torch.empty_like(output)
            with torch.cuda.graph(self.backward_graph, stream=stream, capture_error_mode="thread_local"):
                gradients = torch.autograd.grad(output, trainable, self.dy)
            self.gradients = _split(*gradients)
            self.output = output.detach()
        self.saved = tuple(saved.buffers.values())
        self.stream = torch.cuda.current_stream()
        for tensor in (self.output, *self.saved, *self.gradients):
            tensor.record_stream(self.stream)

    def run(self, graph, targets, sources, outputs):
        if torch.cuda.current_stream(self.output.device) != self.stream:
            raise RuntimeError("Attention replay changed CUDA streams")
        with _capture_lock:
            _copy(targets, sources)
            graph.replay()
            return _owned(outputs)


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pair, *inputs):
        output, *saved = pair.run(pair.forward_graph, pair.inputs, inputs, (pair.output, *pair.saved))
        ctx.pair = pair
        ctx.save_for_backward(*inputs, *saved)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        pair = ctx.pair
        # Every input and saved activation is private to this invocation. Restore them even
        # when a different layer was the last to replay this graph.
        destinations = (*pair.inputs, *pair.saved, pair.dy)
        grads = pair.run(pair.backward_graph, destinations, (*ctx.saved_tensors, grad), pair.gradients)
        return None, *grads, None, None, None, None


class AttentionGraphs:
    """At most one sliding and one full graph pair for a model's first eligible shape."""

    def __init__(self):
        self.entries = {}

    def run(self, policy, body, args):
        device = args[0].device
        key = (
            device,
            policy,
            tuple((t.shape, t.dtype) for t in args),
            torch.are_deterministic_algorithms_enabled(),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        )
        with _capture_lock, torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return None
            if key not in self.entries:
                if len(self.entries) == 2:
                    return None
                self.entries[key] = self._capture(body, args)
            pair = self.entries[key]
            if pair is None or torch.cuda.current_stream() != pair.stream:
                return None
            return _Replay.apply(pair, *args)

    @staticmethod
    @torch.no_grad()
    def _capture(body, args):
        staged = sum(t.numel() * t.element_size() for t in args)
        memory = memory_snapshot()
        if 8 * staged > memory.fresh:
            return None
        try:
            # If capture_end itself raises, restore the caller's stream before eager fallback.
            with torch.cuda.stream(torch.cuda.current_stream()):
                pair = _Pair(body, args)
            if memory_snapshot().reserved > memory.ceiling:
                return None
            logger.info("Captured GPT-OSS attention forward and backward for %s", args[0].shape)
            return pair
        except torch.OutOfMemoryError:
            logger.warning("Insufficient memory for attention replay")
        except RuntimeError as error:
            if not any(s in str(error).lower() for s in ("capture was invalidated", "stream is capturing")):
                raise
            logger.warning("CUDA rejected attention capture: %s", error)
        return None
