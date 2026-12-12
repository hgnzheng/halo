"""Checkpoint a gate/up projection alongside the dispatch's exact sort plan."""

from __future__ import annotations

from threading import Lock
from weakref import ref

from halo.models.gradient_checkpointing import active_recompute_scope

_claim_lock = Lock()


def retain_gate_up(owner, offsets, gate_up):
    # Called only on the no-grad original pass, after the kernel has produced gate_up.
    scope = active_recompute_scope()
    if scope is None or scope.is_recompute or not scope.grad_enabled:
        return
    # The saved alias keeps the whole storage live even when a projection returns a view.
    nbytes = gate_up.untyped_storage().nbytes()
    if getattr(owner, "_halo_price_eager_activations", False):
        owner._halo_measured_gate_bytes = max(getattr(owner, "_halo_measured_gate_bytes", 0), nbytes)
        return
    if not nbytes or nbytes > getattr(owner, "_halo_gate_byte_cap", 0):
        return
    # Price one live activation per layer. A second live checkpoint frame (or a
    # reused layer) recomputes until the first releases its saved activation.
    with _claim_lock:
        live = getattr(owner, "_halo_live_gate", None)
        if live is not None and live() is not None:
            return
        master = owner.gate_up_proj
        saved = gate_up.detach()
        offsets._halo_saved_gate = (id(master), master.data_ptr(), master._version, saved)
        owner._halo_live_gate = ref(saved)


def take_gate_up(owner, offsets):
    entry = getattr(offsets, "_halo_saved_gate", None)
    if entry is None:
        return None
    del offsets._halo_saved_gate
    master = owner.gate_up_proj
    if entry[:3] != (id(master), master.data_ptr(), master._version):
        raise RuntimeError("Expert master changed between checkpoint forward and replay")
    return entry[3]


def gate_retention_caps(prices, spare):
    """Budget a 25% routing margin per gate/up. Later layers release their cache first.
    A larger-than-budgeted receive replays the projection on that rank."""
    caps = [0] * len(prices)
    for i in reversed(range(len(prices))):
        cap = (5 * prices[i] + 3) // 4
        if cap <= spare:
            caps[i] = cap
            spare -= cap
    return caps


def checkpointed_gate_caps(caps, stride, tail):
    return [cap if stride and i % stride == 0 and i < len(caps) - tail else 0 for i, cap in enumerate(caps)]
