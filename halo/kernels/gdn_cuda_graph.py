"""Rank-local CUDA graphs for the rectangular gated delta-rule core."""

from __future__ import annotations

import logging
from threading import Lock
from weakref import ref

import torch

from halo.env import env_flag
from halo.kernels.qwen35_replay_graph import segment_graphs

logger = logging.getLogger(__name__)

_QUERY_BUDGET = 8 << 20


def gdn_cuda_graph_enabled() -> bool:
    return segment_graphs.trial is None and env_flag("HALO_OPT_GDN_CUDA_GRAPH", True)


def supports_gdn_cuda_graph(
    q, *, cu_seqlens, cu_seqlens_cpu, chunk_indices, initial_state, output_final_state, cp_context
) -> bool:
    # FLA derives the number of packed chunks from the boundary values, including on CPU.
    return (
        gdn_cuda_graph_enabled()
        and q.is_cuda
        and q.dtype == torch.bfloat16
        and q.ndim == 4
        and 0 < q.shape[0] * q.shape[1] * q.shape[2] * q.shape[3] * 2 <= _QUERY_BUDGET
        and cu_seqlens is None
        and cu_seqlens_cpu is None
        and chunk_indices is None
        and initial_state is None
        and not output_final_state
        and cp_context is None
        and not torch.is_inference_mode_enabled()
    )


class _GdnGraphPair:
    def __init__(self, inputs, forward, backward, original_prepare=None):
        self.inputs = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in inputs)
        self.finished = torch.cuda.Event()
        self.lease = None
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward = torch.cuda.CUDAGraph()
        self.stage(inputs)

        caller = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            for iteration in range(2):
                state = forward(*self.inputs)
                if iteration == 0:
                    self.grad = torch.ones_like(state[0])
                backward(self.inputs, state, self.grad)
                del state
        caller.wait_stream(side)
        with torch.cuda.graph(self.forward_graph, stream=side):
            self.state = forward(*self.inputs)
        # Forward state stays allocated while backward captures. Replay order is
        # forward, optional backward, then forward again after copy-out.
        with torch.cuda.graph(self.backward, stream=side, pool=self.forward_graph.pool()):
            self.grads = backward(self.inputs, self.state, self.grad)

        self.original_prepare = original_prepare
        self.original = None
        if original_prepare is not None:
            # The original-only graph may run repeatedly before any backward.
            # Give its temporaries their own pool. The pair above shares the
            # recompute/backward pool and a lease protects its saved state.
            def original_output():
                return forward(*original_prepare(self.inputs))[0]

            with torch.cuda.stream(side):
                original_output()
            self.original = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.original, stream=side):
                self.original_output = original_output()

    def stage(self, inputs):
        pairs = zip(self.inputs, inputs, strict=True)
        if not env_flag("HALO_OPT_GDN_FOREACH_COPY", True):
            for dest, src in pairs:
                dest.copy_(src)
            return

        groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        for dest, src in pairs:
            if (
                dest.device == src.device
                and dest.dtype == src.dtype
                and dest.shape == src.shape
                and src.is_contiguous()
                and not src.is_neg()
                and not src.is_conj()
            ):
                destinations, sources = groups.setdefault((dest.device, dest.dtype), ([], []))
                destinations.append(dest)
                sources.append(src)
            else:
                dest.copy_(src)
        for destinations, sources in groups.values():
            if len(destinations) == 1:
                destinations[0].copy_(sources[0])
            else:
                torch._foreach_copy_(destinations, sources)


class _GdnGraphLease:
    """Keeps one recompute's workspace reserved until backward or context destruction."""


class GdnCudaGraphPool:
    """Retains one input signature per device. A different signature runs eager."""

    def __init__(self):
        self._lock = Lock()
        self._entries = {}

    @torch.no_grad()
    def replay_forward(self, inputs, mode, forward, backward, *, recompute, prepare=None):
        """Return a copied output and an optional recompute lease, or None for eager fallback.

        Optional preprocessing must preserve the inputs' shapes, dtypes, and devices.
        """
        device = inputs[0].device
        if not gdn_cuda_graph_enabled() or device.type != "cuda":
            return None
        if any(x.device != device or type(x) not in (torch.Tensor, torch.nn.Parameter) for x in inputs):
            return None
        key = (tuple(x.shape for x in inputs), tuple(x.dtype for x in inputs), device, mode)
        with self._lock, torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                return None
            entry = self._entries.get(device)
            if entry is None:
                if recompute:
                    return None
                pair = _GdnGraphPair(
                    inputs if prepare is None else prepare(inputs), forward, backward,
                    original_prepare=prepare if env_flag("HALO_OPT_GDN_GRAPH_PREP", True) else None,
                )
                self._entries[device] = key, pair
                logger.debug("Captured shared gated delta-rule graphs for %s", key)
            else:
                saved_key, pair = entry
                if key != saved_key or (pair.lease is not None and pair.lease() is not None):
                    return None
                torch.cuda.current_stream().wait_event(pair.finished)
            try:
                if not recompute and prepare is not None and prepare is pair.original_prepare:
                    pair.stage(inputs)
                    pair.original.replay()
                    output = pair.original_output.clone()
                else:
                    if entry is not None:
                        pair.stage(inputs if prepare is None else prepare(inputs))
                    pair.forward_graph.replay()
                    output = pair.state[0].clone()
            finally:
                pair.finished.record()
            lease = _GdnGraphLease() if recompute else None
            pair.lease = ref(lease) if lease is not None else None
            return output, lease

    def replay_backward(self, lease, grad):
        """Consume a recompute lease and return copied gradients, or None for eager fallback."""
        if grad.device.type != "cuda" or type(grad) not in (torch.Tensor, torch.nn.Parameter):
            return None
        with self._lock, torch.cuda.device(grad.device):
            entry = self._entries.get(grad.device)
            if entry is None:
                return None
            _, pair = entry
            if pair.lease is None or pair.lease() is not lease:
                return None
            if (
                not gdn_cuda_graph_enabled()
                or torch.is_grad_enabled()
                or torch.cuda.is_current_stream_capturing()
                or grad.shape != pair.grad.shape
                or grad.dtype != pair.grad.dtype
            ):
                pair.lease = None
                return None
            torch.cuda.current_stream().wait_event(pair.finished)
            try:
                pair.grad.copy_(grad)
                pair.backward.replay()
                return tuple(x.clone() if x is not None else None for x in pair.grads)
            finally:
                pair.finished.record()
                pair.lease = None

    def clear(self):
        """Release idle graph storage after its last replay completes."""
        with self._lock:
            if any(pair.lease is not None and pair.lease() is not None for _, pair in self._entries.values()):
                raise RuntimeError("Cannot clear GDN graphs while checkpoint recompute state is in use")
            for _, pair in self._entries.values():
                pair.finished.synchronize()
            self._entries.clear()


gdn_cuda_graphs = GdnCudaGraphPool()
