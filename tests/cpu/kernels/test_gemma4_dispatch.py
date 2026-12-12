"""Gemma low-latency wire and per-device retention checks without a CUDA driver."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.deepep import gemma4_low_latency as ll
from halo.distributed.expert_parallel.deepep.backends import _GemmaLatencyBackend, configure_gemma_latency
from halo.kernels.gemma4_retention import plan_retention


class _Loopback:
    rank = 7

    def low_latency_dispatch(self, x, ids, capacity, experts, *, use_fp8, **kwargs):
        assert x.shape[1] == ll.WIRE and experts == 128
        src = [[] for _ in range(16)]
        for i, row in enumerate(ids.tolist()):
            for expert in row:
                if expert // 16 == self.rank:
                    src[expert % 16].append(i)
        if not use_fp8:
            src = [list(reversed(r)) for r in src]
        recv = x.new_zeros(16, capacity * 8, ll.WIRE)
        for e, rows in enumerate(src):
            recv[e, : len(rows)] = x[rows]
        counts = torch.tensor(list(map(len, src)), dtype=torch.int32)
        if use_fp8:
            t = recv.float().view(16, -1, 24, 128)
            scales = t.abs().amax(-1).clamp_min(1.0e-6) / 448
            q = (t / scales[..., None]).to(torch.float8_e4m3fn).reshape_as(recv)
            recv = q, scales.transpose(1, 2).contiguous().transpose(1, 2)
        return recv, counts, (src,), None, None

    def low_latency_combine(self, x, ids, weights, handle):
        assert weights.eq(1).all()
        out = torch.zeros(len(ids), ll.WIRE)
        for e, rows in enumerate(handle[0]):
            for j, token in enumerate(rows):
                out[token] += x[e, j].float()
        return out.bfloat16(), None, None


@pytest.mark.parametrize("seed", range(5))
def test_wire(seed):
    torch.manual_seed(seed)
    buf = _Loopback()
    n = 4
    ids = torch.stack([112 + torch.randperm(16)[:8] for _ in range(n)])
    weights = torch.randn(n, 8)
    x = torch.randn(n, ll.HIDDEN).bfloat16()
    y, local, rw, route, counts = ll.dispatch(buf, n, x, ids, weights)
    assert sum(counts) == n * 8
    assert torch.equal(local.ge(0).sum(1), torch.ones(n * 8))
    tokens = route.key % n
    assert torch.equal(rw, weights[tokens])
    assert torch.equal((ids[tokens] - 112).masked_fill(local < 0, -1), local)
    blocks = x.float().view(n, -1, 128)
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1.0e-6) / 448
    gold = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16().view_as(x)
    assert torch.equal(y, gold[tokens])
    assert not torch.equal(x, gold)
    assert torch.equal(ll.combine(buf, y, route), gold * 8)
    grad = torch.randn_like(x)
    dy, reverse = ll.dispatch_grad(buf, grad, route)
    assert torch.equal(dy, grad[tokens])
    dr = torch.randn_like(weights)
    dx, actual = ll.combine(buf, dy, route, reverse=reverse, dr=dr[tokens].masked_fill(local < 0, 0))
    assert torch.equal(dx, grad * 8)
    assert torch.equal(actual, dr)


def test_empty_rank():
    ids = torch.arange(8).view(1, 8)
    buf = _Loopback()
    x = torch.ones(1, ll.HIDDEN, dtype=torch.bfloat16)
    y, _, rw, route, counts = ll.dispatch(buf, 1, x, ids, ids.float())
    assert sum(counts) == 0
    assert not ll.combine(buf, y, route).any()
    dy, reverse = ll.dispatch_grad(buf, x, route)
    dx, dr = ll.combine(buf, dy, route, reverse=reverse, dr=rw)
    assert not dx.any() and not dr.any()


def test_queue_guard(monkeypatch):
    monkeypatch.setenv("NVSHMEM_QP_DEPTH", "1024")
    monkeypatch.setenv("HALO_OPT_GEMMA4_LL_CAPACITY", "4096")
    with pytest.raises(ValueError, match="QP_DEPTH"):
        _GemmaLatencyBackend(SimpleNamespace(dispatch_group=None))
    monkeypatch.setenv("NVSHMEM_QP_DEPTH", "16384")
    backend = _GemmaLatencyBackend(SimpleNamespace(dispatch_group=None))
    for size, k, det in [(4097, 8, False), (1, 4, False), (1, 8, True)]:
        with pytest.raises(ValueError, match="capacity"):
            backend.ensure(size, k, deterministic=det)
    with pytest.raises(ValueError, match="legacy"):
        configure_gemma_latency(SimpleNamespace(backend=None))


def test_retention(monkeypatch):
    monkeypatch.setenv("HALO_OPT_GEMMA4_RETAIN_MIB", "1")
    unit = 1024**2
    first = plan_retention("a", 1024, unit // 2, unit // 4, headroom=unit)
    assert first.output and first.activation
    second = plan_retention("a", 4096, unit // 4, 1, headroom=unit)
    assert second.output and not second.activation
    assert not plan_retention("a", 1024, 1, 1, headroom=unit).output
    assert plan_retention("b", 1024, 1, 1, headroom=unit).activation
    del first
    assert plan_retention("a", 2048, 1, 1, headroom=2).activation
    assert not plan_retention("a", 4096, 1, 1, headroom=0).output
    assert plan_retention("a", 8192, 1, 1, headroom=unit).output
    monkeypatch.setenv("HALO_OPT_GEMMA4_RETAIN_MIB", "0")
    assert not plan_retention("a", 1024, 1, 1, headroom=unit).output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
