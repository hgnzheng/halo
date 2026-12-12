"""BF16 compute copies for FSDP-ignored FP32 expert parameters owned by AdamWBF16."""

from dataclasses import dataclass, field
from threading import Lock

import torch
from torch.utils.weak import WeakTensorKeyDictionary


@dataclass
class _Shadow:
    value: torch.Tensor | None = None
    version: int = -1
    ptr: int = 0
    stream: torch.cuda.Stream | None = None
    lock: Lock = field(default_factory=Lock, repr=False)


# Key by the actual Parameter. The copy belongs to neither the model state dict nor the optimizer checkpoint.
_shadows = WeakTensorKeyDictionary()


def register_expert_shadow(master: torch.Tensor) -> None:
    _shadows.setdefault(master, _Shadow())


def has_expert_shadow(master: torch.Tensor) -> bool:
    return master in _shadows


def _matches(entry: _Shadow, master: torch.Tensor) -> bool:
    return (
        entry.value is not None
        and entry.version == master._version
        and entry.ptr == master.data_ptr()
        and entry.value.shape == master.shape
        and entry.value.device == master.device
        and master.dtype == torch.float32
        and master.is_contiguous()
    )


def expert_shadow(master: torch.Tensor) -> torch.Tensor | None:
    """Read a registered compute copy. First use and external writes (e.g. load_state_dict) rebuild it."""
    entry = _shadows.get(master)
    if entry is None or master.dtype != torch.float32 or not master.is_contiguous():
        return None
    stream = torch.cuda.current_stream(master.device) if master.is_cuda else None
    # A second stream may read the master without waiting for a first-use cast on our stream.
    # Let that caller cast the master itself, as in the ordinary grouped projection.
    with entry.lock:
        if entry.value is not None and entry.value.device == master.device and stream != entry.stream:
            return None
        if not _matches(entry, master):
            entry.value = master.detach().to(torch.bfloat16)
            entry.stream = stream
            entry.version, entry.ptr = master._version, master.data_ptr()
        return entry.value


def shadow_for_update(master: torch.Tensor) -> torch.Tensor | None:
    """Only a current copy may be retired as current after a device-side skipped step."""
    entry = _shadows.get(master)
    if entry is not None and _matches(entry, master):
        if master.is_cuda and entry.stream != torch.cuda.current_stream(master.device):
            return None
        return entry.value
    return None


def finish_shadow_update(master: torch.Tensor, value: torch.Tensor) -> None:
    entry = _shadows[master]
    if entry.value is not value:
        raise RuntimeError("Expert compute copy changed during AdamW")
    torch.autograd.graph.increment_version(value)
    entry.version = master._version
