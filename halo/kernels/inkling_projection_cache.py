"""Keep the two frozen expert projection results across one reentrant checkpoint.

The graph builder gives each visit its own dictionary. Its forward CUDA graph
writes these buffers on every replay. The backward graph reads them before
the shared graph pool reuses the storage. No table survives graph construction.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from halo.kernels.inkling_retention import measure_region, measuring

_projection_frame = ContextVar("inkling_projection_frame", default=None)


class ProjectionCacheError(RuntimeError):
    """A checkpoint's real projections differ from the selected policy."""


@contextmanager
def projection_frame(outputs, replay, gate_only=False, expected=None):
    token = _projection_frame.set((outputs, replay, gate_only))
    try:
        yield
        if not replay and expected is not None and len(outputs) != expected:
            raise ProjectionCacheError(f"expected {expected} frozen expert products, captured {len(outputs)}")
        if replay and outputs:
            raise ProjectionCacheError("Inkling checkpoint left an unmatched expert projection")
    finally:
        _projection_frame.reset(token)


def frozen_product(fn, x, weight, *args, **kwargs):
    if measuring():
        with measure_region("gate" if weight.size(-1) == weight.size(-2) else "down"):
            return fn(x, weight, *args, **kwargs)
    frame = _projection_frame.get()
    if frame is None or weight.requires_grad:
        return fn(x, weight, *args, **kwargs)
    outputs, replay, gate_only = frame
    # Mini's gate/up bank is [E,H,2I] with 2I=H. Down is [E,I,H].
    if gate_only and weight.size(-1) != weight.size(-2):
        return fn(x, weight, *args, **kwargs)
    # The two physical weights are distinct. Match the exact frozen storage
    # and layout even when autocast or the loader supplies a view.
    key = (weight.data_ptr(), weight._version, weight.shape, weight.stride(), weight.dtype, x.shape, x.dtype, x.device)
    if replay:
        if key not in outputs:
            raise ProjectionCacheError("Inkling checkpoint changed expert projection geometry")
        return outputs.pop(key)
    if key in outputs:
        raise ProjectionCacheError("Inkling checkpoint used one expert projection twice")
    value = fn(x, weight, *args, **kwargs)
    outputs[key] = value.detach()
    return value
