"""CPU contracts for the frozen Mini graph and its admission policy."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import inkling_dense as dense
from halo.kernels import inkling_head_tiles as head
from halo.kernels import inkling_retention as retention
from halo.kernels.inkling_chunked_head import fixed_tiles
from halo.kernels.inkling_triton_kernels_v5 import capture_with_backoff
from halo.models.families.inkling2_replay import _layout_matches


@pytest.mark.parametrize("width,outputs", [(64, 32), (32, 64)])
def test_frozen_pack_orientation_scales_and_lora_gradients(width, outputs):
    torch.manual_seed(19)
    w = torch.randn(outputs, width, dtype=torch.bfloat16)
    w[0].zero_()
    pack = dense.pack_frozen(w)
    assert torch.equal(pack.codes.float().T, pack.transpose.float())
    assert pack.columns[0, 0] == 1
    x = torch.randn(2, 16, width, dtype=w.dtype, requires_grad=True)
    a = torch.randn(4, width, dtype=w.dtype, requires_grad=True)
    b = torch.randn(outputs, 4, dtype=w.dtype, requires_grad=True)
    frozen = dense.FrozenLinear.apply(x, pack)
    q, s = dense.quantize_dense(x.detach().flatten(0, 1))
    ref = ((q.float() @ pack.codes.T.float()) * s[:, None] * pack.columns).bfloat16()
    torch.testing.assert_close(frozen.flatten(0, 1), ref, atol=0, rtol=0)
    dy = torch.randn_like(frozen)
    dx = torch.autograd.grad(frozen, x, dy, retain_graph=True)[0]
    dq, ds = dense.quantize_dense(dy.flatten(0, 1).float() * pack.columns)
    expected = ((dq.float() @ pack.codes.float()) * ds[:, None]).bfloat16()
    torch.testing.assert_close(dx.flatten(0, 1), expected, atol=0, rtol=0)
    adapter = F.linear(F.linear(x, a), b)
    got = torch.autograd.grad(frozen + adapter, (a, b), dy, retain_graph=True)
    torch.testing.assert_close(got, torch.autograd.grad(adapter, (a, b), dy), atol=0, rtol=0)
    with pytest.raises(ValueError):
        dense.pack_frozen(w.requires_grad_())


def test_gate_pair_and_weight_invalidation():
    torch.manual_seed(17)
    w, v, x = [torch.randn(32, 64, dtype=torch.bfloat16) for _ in range(3)]
    pair = dense.pack_frozen(w, v)
    outputs = dense.FrozenLinear.apply(x, pair).chunk(2, -1)
    for actual, weight in zip(outputs, (w, v), strict=True):
        torch.testing.assert_close(actual, dense.FrozenLinear.apply(x, dense.pack_frozen(weight)), atol=0, rtol=0)
    w.mul_(0.25)
    assert pair.signature != dense.signature((w, v))


@pytest.mark.parametrize("seq,batch", [(1024, 1), (2048, 3), (4096, 1), (8192, 1)])
def test_single_probe_and_memory_limits(seq, batch):
    tokens = seq * batch
    sample = {
        name: retention.Cost(kib * tokens * 1024, ms)
        for name, kib, ms in (("gate", 36, 0.5), ("down", 36, 0.2), ("region", 77, 1.0), ("full", 306, 5.0))
    }
    costs = retention.estimate_visits(sample, tokens, seq)
    assert len(costs) == 48
    assert costs[29]["full"].live > costs[17]["full"].live > costs[16]["full"].live
    budget = 36 << 30
    for plan, cache in retention.capture_plans(
        costs,
        costs,
        budget,
        sample["gate"].live,
        sample["down"].live,
        hybrid=True,
        cache_enabled=False,
    ):
        used = 0
        for index, mode in plan.items():
            choices = retention.options(costs[index], sample["gate"].live, sample["down"].live, True)
            used += next(n for key, n, _ in choices if key == mode)
        assert cache == 0 and used <= budget


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("external", [None, 7])
def test_static_tiles_match_softcapped_head_and_gradient(monkeypatch, empty, external):
    def tile(x, weight, labels, vocab, cap, den):
        with torch.enable_grad():
            h = x.detach().requires_grad_()
            z = cap * torch.tanh(F.linear(h, weight[:vocab]) / cap)
            nll = F.cross_entropy(z, labels, reduction="sum")
            grad = torch.autograd.grad(nll / den, h)[0]
        ent = -(z.log_softmax(-1) * z.softmax(-1)).sum(-1)
        return grad, torch.stack((nll, (z.argmax(-1) == labels).sum(), ent[labels != -100].sum()))

    monkeypatch.setattr(head, "tile_head", tile)
    x, w = torch.randn(17, 8), torch.randn(27, 8)
    y = torch.randint(24, (17,))
    y[:: 1 if empty else 3] = -100
    dx, values = fixed_tiles(x, w, y, 24, 3.0, external, 4)
    count = (y != -100).sum()
    den = count if external is None else external
    grad, metrics = tile(x, w, y, 24, 3.0, den)
    ref = torch.stack((metrics[0] / den, metrics[1] / count.clamp_min(1), metrics[2]))
    torch.testing.assert_close(values, ref, equal_nan=True)
    torch.testing.assert_close(dx, grad)
    assert not dx[y == -100].count_nonzero()


def test_capture_failure_has_bounded_retries(monkeypatch):
    attempts = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def build(retain, selective, cache):
        attempts.append((retain, selective, cache))
        if retain:
            raise torch.OutOfMemoryError("synthetic private pool pressure")
        return "recompute"

    assert capture_with_backoff(48, build, allow_selective=True) == "recompute"
    assert attempts == [(48, 0, False), (48, 48, False), (24, 0, False), (0, 0, False)]
    attempts.clear()
    assert capture_with_backoff(0, build, allow_selective=True) == "recompute"
    assert attempts == [(0, 0, False)]


def test_replay_guard_preserves_document_boundaries():
    mask = torch.ones(2, 8, dtype=torch.long)
    pos = torch.arange(8)[None]
    assert _layout_matches(mask, mask.clone(), pos, pos.clone())
    assert _layout_matches(None, None, None, pos)
    assert not _layout_matches(mask, None, pos, pos)
    assert not _layout_matches(None, mask, pos, pos)
    assert not _layout_matches(mask, mask.float(), pos, pos)
    assert not _layout_matches(mask, mask, pos, pos.expand(2, -1))
    assert not _layout_matches(mask, mask.clone(), pos, pos % 4)
    assert not _layout_matches(mask, mask.tril(), pos, pos.clone())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
