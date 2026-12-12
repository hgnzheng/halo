"""Eight sender streams, delayed communication and full-axis weight gradients on CPU."""

from types import SimpleNamespace

import pytest
import torch

from halo.distributed.expert_parallel.moe_layer.backward_overlap import _split_retention_delta
from halo.entrypoints.qwen35_execution import resolve_qwen35_execution
from tests.cpu.parallelism.test_qwen35_pipeline import _TwoRanks
from tests.cpu.parallelism.test_qwen_ep_bwd_dw_overlap import _checkpointed_layer, _Completion


class _Senders(_TwoRanks):
    # Interleave the input rows of eight senders. Each sender retains its own
    # order, but concatenating the two receives gives the wrong dW order.
    def dispatch_forward(self, x, topk_idx, topk_weights):
        self.log.append("dispatch")
        mask = topk_idx < 32
        rows = mask.any(-1).nonzero().flatten()
        sender = (rows + getattr(self, "sent", 0)) % 8
        self.sent = getattr(self, "sent", 0) + len(x)
        rows = rows[sender.argsort(stable=True)]
        ids = topk_idx.masked_fill(~mask, -1)[rows]
        prefix = torch.zeros((8, 8), dtype=torch.int32)
        prefix[:, 5] = torch.bincount(sender, minlength=8).cumsum(0)
        counts = torch.bincount(ids[ids >= 0], minlength=32)
        return x[rows], ids, topk_weights[rows], (prefix, rows, len(x)), tuple(counts.tolist())

    def combine_backward_async(self, grad, handle):
        self.log.append("cached_dispatch_async")
        received = grad[handle[1]]
        pending = torch.full_like(received, float("nan"))
        return pending, _Completion(self.log, (pending,), (received,))


def _run(monkeypatch, ids, seed, mode, log, *, fail_dw=False):
    def invoke(layer, checkpointed, routed, hidden, routing, grad_out):
        layer.dispatcher.ep_config = SimpleNamespace(dispatch_ep_rank=5)
        layer.dispatcher.backend = _Senders(layer.dispatcher, log, supports_async=True)
        if mode == "direct":
            layer._halo_unchecked_expert = layer._split_admitted = True
            return layer._dispatch_compute_combine(hidden, ids, routing, hidden.dtype)
        return checkpointed(routed, hidden, routing)

    with monkeypatch.context() as m:
        m.setenv("HALO_OPT_HF_TWO_CHUNK_EP", str(int(mode != "single")))
        m.setenv("HALO_OPT_HF_SPLIT_BACKWARD", str(int(mode in ("pipeline", "direct"))))
        run = _checkpointed_layer(m, ids, log, run_checkpoint=invoke, seed=seed, local_experts=32, fail_dw=fail_dw)
        log.clear()
        loss = torch.nn.functional.cross_entropy(run.output.float(), run.grad_out.argmax(-1))
        loss.backward()
        if mode != "direct":
            assert torch.equal(run.recomputed[0], run.output)
        return [loss.detach(), run.output.detach(), *(x.grad for x in run.inputs)]


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("tokens", [7168, 6144])
def test_pipeline_parity(monkeypatch, seed, tokens):
    rng = torch.Generator().manual_seed(seed)
    ids = torch.rand((tokens, 256), generator=rng).topk(8).indices
    expected = _run(monkeypatch, ids, seed, "single", [])
    merged = _run(monkeypatch, ids, seed, "merged", [])
    log = []
    got = _run(monkeypatch, ids, seed, "pipeline", log)
    assert log == [
        "cached_dispatch",
        "cached_dispatch_async",
        "dX_down",
        "dX_gate_up",
        "wait",
        "reverse_combine_async",
        "dX_down",
        "dX_gate_up",
        "wait",
        "reverse_combine_async",
        "dW_down",
        "dW_gate_up",
        "wait",
    ]
    for actual in (got, merged):
        for a, b in zip(actual, expected, strict=True):
            assert a.dtype == b.dtype and a.isfinite().all()
            assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("empty", ["a", "b", "both", "neither"])
def test_uneven_halves(monkeypatch, empty):
    ids = torch.arange(8).repeat(4097, 1)
    if empty in ("a", "both"):
        ids[:2049] += 64
    if empty in ("b", "both"):
        ids[2049:] += 64
    reference = _run(monkeypatch, ids, 91, "merged", [])
    log = []
    result = _run(monkeypatch, ids, 91, "pipeline", log)
    assert log.count("wait") == 3 and log.count("reverse_combine_async") == 2
    for a, b in zip(result, reference, strict=True):
        assert a is None if b is None else torch.equal(a, b)


@pytest.mark.parametrize("threshold", [1, 160_000_000])
def test_direct_uses_original_projection_budget(monkeypatch, threshold):
    ids = torch.rand((4096, 256), generator=torch.Generator().manual_seed(23)).topk(8).indices
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", str(threshold))
    reference = _run(monkeypatch, ids, 11, "single", [])
    log = []
    direct = _run(monkeypatch, ids, 11, "direct", log)
    assert log.count("wait") == 3 and log.count("dW_gate_up") == 1
    assert all(torch.equal(x, y) for x, y in zip(direct, reference, strict=True))


@pytest.mark.parametrize("threshold,small,columns", [(1, False, 29), (500, False, 51), (500, True, 45)])
def test_split_retention_prices_direct_storage(monkeypatch, threshold, small, columns):
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", str(threshold))
    monkeypatch.setenv("HALO_OPT_SMALL_MOE_TAIL", str(int(small)))
    chunks = [
        (torch.empty(n, 16, dtype=torch.bfloat16), torch.empty(n, 2, dtype=torch.long),
         torch.empty(n, 2), None, counts)
        for n, counts in [(2, (2, 1)), (3, (1, 3))]
    ]
    # Seven valid routes, ten original slots and four expert offsets.
    maps = 7 * 16 + 10 * 12 + 4 * 4
    receive = 5 * (16 * 2 + 2 * (8 + 4))
    assert _split_retention_delta(chunks, 12) == 7 * columns * 2 + maps - receive


def test_completion_after_weight_failure(monkeypatch):
    log = []
    with pytest.raises(RuntimeError, match="mock dW failure"):
        _run(monkeypatch, torch.arange(8).repeat(4096, 1), 1, "pipeline", log, fail_dw=True)
    assert log[-3:] == ["reverse_combine_async", "dW_down", "wait"]


@pytest.mark.parametrize("length,batch,split", [(1365, 3, False), (2048, 2, True), (4096, 2, True), (8192, 1, False)])
def test_large_batch_policy(length, batch, split):
    flags = resolve_qwen35_execution(length, batch)
    assert flags["HALO_OPT_HF_TWO_CHUNK_EP"] == split
    assert flags["HALO_OPT_HF_FLAT_REPLICA_GRADS"] == (split or flags["HALO_OPT_HF_SEGMENTS"])


def test_independent_switches(monkeypatch):
    for key, other in (("TWO_CHUNK_EP", "FLAT_REPLICA_GRADS"), ("FLAT_REPLICA_GRADS", "TWO_CHUNK_EP")):
        with monkeypatch.context() as m:
            m.setenv("HALO_OPT_HF_" + key, "0")
            flags = resolve_qwen35_execution(1024, 7)
            assert not flags["HALO_OPT_HF_" + key] and flags["HALO_OPT_HF_" + other]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
