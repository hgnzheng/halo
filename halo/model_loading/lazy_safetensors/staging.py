"""Bounded host staging for memory-mapped checkpoint slices."""

import logging
import os
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)
_SLOT_BYTES = 32 << 20


def prefetch_enabled(device: str) -> bool:
    return torch.device(device).type == "cuda" and env_flag("HALO_SAFETENSORS_PREFETCH", True)


def _pieces(sources: Iterable[torch.Tensor], capacity: int):
    for source in sources:
        # Safetensors may return a strided view for a non-leading shard dimension.
        flat = source.contiguous().view(-1)
        for offset in range(0, max(1, flat.numel()), capacity // flat.element_size()):
            chunk = flat[offset : offset + capacity // flat.element_size()]
            yield source.shape, offset, chunk, offset + chunk.numel() == flat.numel()


def _fill(view, raw, previous):
    if previous is not None:
        previous.synchronize()
    return view.copy_(raw)


def staged_tensors(sources: Iterable[torch.Tensor], device: torch.device) -> Iterator[torch.Tensor]:
    """Fill up to four slots ahead. Only the consumer allocates device storage, one destination at a time.

    The CPU destination exercises the same slot lifecycle without pinning. A CUDA event fences each
    slot before reuse, including on the last partial chunk. Drain in-flight transfers on exceptions.
    """
    workers = min(4, os.cpu_count() or 1)
    cuda = device.type == "cuda"
    try:
        slots = [torch.empty(_SLOT_BYTES, dtype=torch.uint8, device="cpu", pin_memory=cuda) for _ in range(workers)]
    except RuntimeError as exc:
        if not cuda:
            raise
        logger.warning("Cannot pin checkpoint staging buffers (%s). Copying synchronously.", exc)
        yield from (source.to(device) for source in sources)
        return

    stream = torch.cuda.Stream(device=device) if cuda else None
    caller = torch.cuda.current_stream(device) if cuda else None
    pending = deque()
    pieces = iter(_pieces(sources, _SLOT_BYTES))
    with ThreadPoolExecutor(max_workers=workers) as pool:

        def enqueue(slot, previous=None):
            piece = next(pieces, None)
            if piece is not None:
                shape, offset, raw, last = piece
                view = slot[: raw.nbytes].view(raw.dtype)
                pending.append((slot, shape, offset, last, pool.submit(_fill, view, raw, previous)))

        def copy_tensor():
            # Return from a function rather than suspending a generator holding the
            # source allocation through a subsequent cast or fan-in.
            while True:
                slot, shape, offset, last, ready = pending.popleft()
                chunk = ready.result()
                if offset == 0:
                    target = torch.empty(shape, dtype=chunk.dtype, device=device)
                    if cuda:
                        # Storage belongs to the caller's allocator stream, including after the load.
                        stream.wait_stream(caller)
                dest = target.view(-1)[offset : offset + chunk.numel()]
                if cuda:
                    with torch.cuda.stream(stream):
                        dest.copy_(chunk, non_blocking=True)
                        done = stream.record_event()
                    if last:
                        caller.wait_event(done)
                else:
                    dest.copy_(chunk)
                enqueue(slot, done if cuda else None)
                if last:
                    return target

        try:
            for slot in slots:
                enqueue(slot)
            while pending:
                yield copy_tensor()
        finally:
            if cuda:
                stream.synchronize()
