"""Fixed-shape replay of the frozen gate during the original checkpoint forward."""

import threading

import torch


class GateReplay:
    def __init__(self, cuda):
        self.cuda = cuda
        self.stream = None
        self.pool = None
        self.phases = {}
        self.lock = threading.Lock()

    def run(self, phase, args, body, eps, keep):
        cuda = self.cuda
        stream = cuda.current_stream(args[0].device)
        signature = (
            eps,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            tuple((a.shape, a.dtype, a.device) for a in args),
        )
        if cuda.is_current_stream_capturing() or not self.lock.acquire(blocking=False):
            return body(*args)[:keep]
        try:
            entry = self.phases.get(phase)
            if (self.stream is not None and self.stream != stream) or (entry is not None and entry[0] != signature):
                return body(*args)[:keep]
            if entry is None:
                self.stream = stream
                if self.pool is None:
                    self.pool = cuda.graph_pool_handle()
                static = tuple(torch.empty_like(a, memory_format=torch.contiguous_format) for a in args)
                for dst, src in zip(static, args, strict=True):
                    dst.copy_(src)
                capture_stream = cuda.Stream(device=args[0].device)
                capture_stream.wait_stream(stream)
                with cuda.stream(capture_stream):
                    # Allocate persistent destinations outside the shared private pool.
                    outputs = tuple(torch.empty_like(x) for x in body(*static))
                stream.wait_stream(capture_stream)
                graph = cuda.CUDAGraph()
                with cuda.graph(graph, pool=self.pool, stream=capture_stream):
                    for dst, src in zip(outputs, body(*static), strict=True):
                        dst.copy_(src)
                self.phases[phase] = signature, static, outputs, graph
            else:
                _, static, outputs, graph = entry
                for dst, src in zip(static, args, strict=True):
                    dst.copy_(src)
            graph.replay()
            # Each outstanding checkpoint consumer owns its results. The shared
            # pool contains only scratch with no live values between replays.
            return tuple(dst.clone() for dst in outputs[:keep])
        finally:
            self.lock.release()


_gate = GateReplay(torch.cuda)


def replay_gate(phase, args, body, eps, keep):
    if torch.is_inference_mode_enabled() or (
        torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1
    ):
        return body(*args)[:keep]
    with torch.cuda.device(args[0].device):
        return _gate.run(phase, args, body, eps, keep)
