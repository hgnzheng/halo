"""Budget optional Gemma expert tensors per device across live autograd graphs."""

import threading
import weakref
from typing import NamedTuple

import torch

from halo.env import env_int
from halo.runtime.device_caps import memory_snapshot

_lock = threading.Lock()
_live = weakref.WeakSet()


class _Lease:
    def __init__(self, device, size):
        self.device = device
        self.size = size


class ExpertRetention(NamedTuple):
    output: bool
    activation: bool
    lease: _Lease | None


def plan_retention(device, tokens, output_bytes, activation_bytes, *, headroom=None):
    """Charge the received assignments, including routing skew. No admission changes a collective."""
    if tokens == 0 or output_bytes == 0:
        return ExpertRetention(False, False, None)
    if min(tokens, output_bytes, activation_bytes) < 0:
        raise ValueError("Negative expert tensor size")
    limit = env_int("HALO_OPT_GEMMA4_RETAIN_MIB", None)
    if limit is not None and limit < 0:
        raise ValueError("HALO_OPT_GEMMA4_RETAIN_MIB must be nonnegative")
    if headroom is None:
        memory = memory_snapshot()
        headroom = memory.remaining(torch.cuda.memory_allocated(device))
        budget = memory.ceiling // 6
    else:
        budget = headroom
    if limit is not None:
        budget = limit << 20
    with _lock:
        live = sum(item.size for item in _live if item.device == device)
        available = min(budget - live, headroom)
        if output_bytes > available:
            return ExpertRetention(False, False, None)
        retain_act = output_bytes + activation_bytes <= available
        lease = _Lease(device, output_bytes + (activation_bytes if retain_act else 0))
        _live.add(lease)
    return ExpertRetention(True, retain_act, lease)
