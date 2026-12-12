"""Local CUDA capability and allocator snapshots. Never cache free memory."""

import json
from dataclasses import dataclass
from functools import lru_cache

import torch

from halo.env import env_str

BF16_TARGETS = frozenset({(9, 0), (10, 0), (10, 3), (12, 0)})


@dataclass(frozen=True)
class Memory:
    total: int
    free: int
    reserved: int = 0
    inactive: int = 0
    fraction: float = 1.0

    def __post_init__(self):
        if not (
            0 <= self.free <= self.total
            and 0 <= self.inactive <= self.reserved <= self.total
            and 0 <= self.fraction <= 1
        ):
            raise ValueError("Invalid device memory snapshot")

    @property
    def reserve(self):
        return min(self.total // 20, 4 << 30)

    @property
    def ceiling(self):
        # Inactive splits can serve compatible allocations. Private pools exclude all reserved bytes in fresh.
        usable = min(self.total, self.free + self.reserved) - self.reserve
        return max(0, min(int(self.total * self.fraction), usable))

    def remaining(self, baseline, pending=0):
        return max(0, self.ceiling - baseline - pending)

    @property
    def fresh(self):
        """Bytes available for a new private pool without reclaiming cached segments."""
        return self.remaining(self.reserved)


@dataclass(frozen=True)
class DeviceCaps:
    capability: tuple[int, int]
    sms: int
    p2p: bool

    @property
    def portable(self):
        return self.capability in BF16_TARGETS

    @property
    def hopper(self):
        return self.capability == (9, 0)

    @property
    def native_ep(self):
        return self.p2p and self.capability in {(9, 0), (10, 0), (10, 3)}

    def legacy_sms(self, experts):
        # One send/receive pair per channel. Leave more compute for wide expert banks.
        pairs = (self.sms * (3 if experts >= 256 else 6) + 10) // 20
        return 2 * max(1, min(self.sms // 2, pairs))


@lru_cache(maxsize=16)
def _parse(raw):
    spec = json.loads(raw)
    sm = spec["sm"]
    if type(sm) is not int or sm < 10 or type(spec["sms"]) is not int or spec["sms"] < 2:
        raise ValueError("Expected integer sm and sms in HALO_HARDWARE_CAPS_OVERRIDE")
    if type(spec["p2p"]) is not bool:
        raise ValueError("Expected boolean p2p in HALO_HARDWARE_CAPS_OVERRIDE")
    total = spec["total_bytes"]
    memory = Memory(
        total,
        spec.get("free_bytes", total),
        spec.get("reserved_bytes", 0),
        spec.get("inactive_split_bytes", 0),
        spec.get("fraction", 1.0),
    )
    return DeviceCaps(divmod(sm, 10), spec["sms"], spec["p2p"]), memory


def _override():
    raw = env_str("HALO_HARDWARE_CAPS_OVERRIDE")
    if raw and not torch.cuda.is_available():
        return _parse(raw)
    return None


def capability(device=None):
    override = _override()
    if override:
        return override[0].capability
    if device is not None:
        return torch.cuda.get_device_capability(device)
    return torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)


def device_caps():
    override = _override()
    if override:
        return override[0]
    if not torch.cuda.is_available():
        return DeviceCaps((0, 0), 0, False)
    index = torch.cuda.current_device()
    sms = torch.cuda.get_device_properties(index).multi_processor_count
    count = torch.cuda.device_count()
    try:
        peer = count > 1 and all(
            torch.cuda.can_device_access_peer(index, other) for other in range(count) if other != index
        )
    except RuntimeError:
        peer = False
    return DeviceCaps(capability(), sms, peer)


def memory_snapshot():
    override = _override()
    if override:
        return override[1]
    free, total = torch.cuda.mem_get_info()
    return Memory(
        total,
        free,
        torch.cuda.memory_reserved(),
        torch.cuda.memory_stats().get("inactive_split_bytes.all.current", 0),
        torch.cuda.memory.get_per_process_memory_fraction(),
    )
