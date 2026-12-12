"""One original-forward router graph per device, shared across Qwen3.5 decoder layers."""

import logging
from threading import Lock

import torch
import torch.nn.functional as F

from halo.env import env_flag
from halo.kernels.qwen35_replay_graph import copy_graph_tensors, segment_graphs
from halo.runtime.device_caps import memory_snapshot

logger = logging.getLogger(__name__)


def _select(hidden, weight, bias, top_k):
    # A lower-precision unshard must not lower the precision of the router projection.
    with torch.autocast("cuda", enabled=False):
        logits = F.linear(hidden.float(), weight.float())
    scores = logits.float()
    indices = torch.topk(scores.softmax(-1) + bias, top_k, dim=-1).indices
    return indices, scores.gather(-1, indices).softmax(-1)


class _CapturedRouter:
    def __init__(self, inputs, top_k):
        self.inputs = tuple(x.clone() for x in inputs)
        self.stream = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(self.stream)
        with torch.cuda.stream(side):
            _select(*self.inputs, top_k)
        self.stream.wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=side):
            self.outputs = _select(*self.inputs, top_k)

    def replay(self, inputs):
        if env_flag("HALO_OPT_HF_WIDE_GRAPH"):
            copy_graph_tensors(self.inputs, inputs)
        else:
            for dst, src in zip(self.inputs, inputs, strict=True):
                dst.copy_(src)
        self.graph.replay()
        return tuple(x.clone() for x in self.outputs)


class RouterGraphPool:
    def __init__(self):
        self.entries = {}
        self.lock = Lock()

    def run(self, hidden, weight, bias, top_k):
        # The same stream owns staging, replay and copy-out. Another stream or
        # shape uses eager. Keep one bounded workspace per device.
        inputs = hidden, weight, bias
        if (
            segment_graphs.trial is not None
            or torch.is_grad_enabled()
            or torch.is_inference_mode_enabled()
            or not hidden.is_cuda
            or any(type(x) not in (torch.Tensor, torch.nn.Parameter) for x in inputs)
            or any(x.device != hidden.device or not x.is_contiguous() for x in inputs)
            or hidden.ndim != 2
            or hidden.shape[0] == 0
            or hidden.shape[1] != 2048
            or weight.shape != (256, 2048)
            or bias.shape != (256,)
            or bias.dtype != torch.float32
            or hidden.dtype not in (torch.bfloat16, torch.float32)
            or weight.dtype not in (hidden.dtype, torch.float32)
            or not 0 < top_k <= 256
            or torch.get_float32_matmul_precision() != "highest"
        ):
            return None
        key = hidden.shape, hidden.dtype, weight.dtype, top_k, torch.are_deterministic_algorithms_enabled()
        with self.lock, torch.cuda.device(hidden.device):
            if torch.cuda.is_current_stream_capturing():
                return None
            entry = self.entries.get(hidden.device)
            if entry is None:
                # Stage the live inputs and a possible cast for the projection.
                # Allow three FP32 score planes and both copies of the top-k outputs.
                rows, width = hidden.shape
                estimate = sum(x.nbytes for x in inputs) + rows * (
                    width * 4 + 12 * weight.shape[0] + 24 * top_k
                )
                if weight.dtype != torch.float32:
                    estimate += weight.numel() * 4
                budget = (256 if env_flag("HALO_OPT_HF_WIDE_GRAPH") else 128) << 20
                if estimate > budget or memory_snapshot().fresh < estimate:
                    return None
                router = _CapturedRouter(inputs, top_k)
                self.entries[hidden.device] = key, router
                logger.info("Captured Qwen router graph for %s on %s", hidden.shape, hidden.device)
            else:
                saved_key, router = entry
                if saved_key != key or torch.cuda.current_stream() != router.stream:
                    return None
            return router.replay(inputs)


qwen35_router_graphs = RouterGraphPool()
