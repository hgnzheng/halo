"""CPU unit tests for explicit FSDP2 forward/backward prefetch wiring."""

from __future__ import annotations

import pytest
import torch.nn as nn

from halo.distributed import fsdp as fsdp_mod
from halo.distributed.fsdp import _configure_fsdp2_prefetch


class _FakeFSDPUnit(nn.Module):
    def __init__(self, state_obj: object) -> None:
        super().__init__()
        self._state_obj = state_obj
        self.fwd_prefetched: list[list[_FakeFSDPUnit]] = []
        self.bwd_prefetched: list[list[_FakeFSDPUnit]] = []

    def _get_fsdp_state(self):
        return self._state_obj

    def set_modules_to_forward_prefetch(self, modules: list[_FakeFSDPUnit]) -> None:
        self.fwd_prefetched.append(list(modules))

    def set_modules_to_backward_prefetch(self, modules: list[_FakeFSDPUnit]) -> None:
        self.bwd_prefetched.append(list(modules))


def test_fsdp2_prefetch_zero2_forward_only(monkeypatch):
    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPUnit)
    monkeypatch.setenv("HALO_OPT_FSDP2_PREFETCH", "1")
    embed = _FakeFSDPUnit(object())
    u0, u1, u2 = _FakeFSDPUnit(object()), _FakeFSDPUnit(object()), _FakeFSDPUnit(object())

    n = _configure_fsdp2_prefetch(embed, [u0, u1, u2], reshard_after_forward=False, has_looped_layers=False)
    assert n == 3
    assert embed.fwd_prefetched == [[u0]]
    assert u0.fwd_prefetched == [[u1]]
    assert u1.fwd_prefetched == [[u2]]
    assert u2.fwd_prefetched == []
    # ZeRO-2 keeps all units gathered through backward -> zero backward prefetch calls.
    assert all(len(u.bwd_prefetched) == 0 for u in (embed, u0, u1, u2))


def test_fsdp2_prefetch_zero3_forward_and_backward(monkeypatch):
    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPUnit)
    monkeypatch.setenv("HALO_OPT_FSDP2_PREFETCH", "1")
    embed = _FakeFSDPUnit(object())
    u0, u1, u2 = _FakeFSDPUnit(object()), _FakeFSDPUnit(object()), _FakeFSDPUnit(object())

    n = _configure_fsdp2_prefetch(embed, [u0, u1, u2], reshard_after_forward=True, has_looped_layers=False)
    assert n == 3
    assert u0.bwd_prefetched == []
    assert u1.bwd_prefetched == [[u0]]
    assert u2.bwd_prefetched == [[u1]]


def test_fsdp2_prefetch_skips_looped_or_disabled_or_shared_state(monkeypatch):
    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPUnit)
    embed = _FakeFSDPUnit(object())
    shared_state = object()
    u0, u1 = _FakeFSDPUnit(shared_state), _FakeFSDPUnit(shared_state)

    monkeypatch.setenv("HALO_OPT_FSDP2_PREFETCH", "1")
    assert _configure_fsdp2_prefetch(embed, [u0, u1], reshard_after_forward=False, has_looped_layers=True) == 0
    # Shared state between u0 and u1 must not self-prefetch u0 -> u1, only embed -> u0.
    assert _configure_fsdp2_prefetch(embed, [u0, u1], reshard_after_forward=False, has_looped_layers=False) == 1
    assert u0.fwd_prefetched == []

    monkeypatch.setenv("HALO_OPT_FSDP2_PREFETCH", "0")
    u2, u3 = _FakeFSDPUnit(object()), _FakeFSDPUnit(object())
    assert _configure_fsdp2_prefetch(embed, [u2, u3], reshard_after_forward=True, has_looped_layers=False) == 0


@pytest.mark.parametrize("reshard", [False, True])
def test_two_unit_lookahead_only_for_retained_weights(monkeypatch, reshard):
    monkeypatch.setattr(fsdp_mod, "FSDPModule", _FakeFSDPUnit)
    embed, a, b, c, d = [_FakeFSDPUnit(object()) for _ in range(5)]
    heads = [a, b, c, d]
    n = _configure_fsdp2_prefetch(
        embed, heads, reshard_after_forward=reshard, has_looped_layers=False, lookahead=True
    )
    assert n == len(heads)
    requests = [m.fwd_prefetched for m in (embed, *heads)]
    if reshard:
        assert requests == [[[a]], [[b]], [[c]], [[d]], []]
        assert [m.bwd_prefetched for m in heads] == [[], [[a]], [[b]], [[c]]]
    else:
        assert requests == [[[a, b]], [[c]], [[d]], [], []]
        assert all(not m.bwd_prefetched for m in heads)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
