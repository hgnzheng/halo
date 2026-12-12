"""CPU coverage of graph admission, buffer ownership and FSDP storage changes."""

from collections import Counter
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from halo.kernels import qwen35_replay_graph as decoder
from halo.models import qwen35_trunk_graph as trunk
from halo.runtime.device_caps import Memory


@pytest.mark.parametrize("batch,sequence", [(1, 4096), (3, 2048), (7, 1024)])
def test_original_admits_larger_training_shapes(monkeypatch, batch, sequence):
    x = torch.empty(batch, sequence, 2048, dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    scope = SimpleNamespace(grad_enabled=True, is_recompute=False)
    monkeypatch.setattr(trunk, "active_recompute_scope", lambda: scope)
    with torch.no_grad():
        monkeypatch.setenv("HALO_OPT_HF_EXTENDED_GRAPHS", "0")
        assert not trunk._original(x)
        monkeypatch.setenv("HALO_OPT_HF_EXTENDED_GRAPHS", "1")
        assert trunk._original(x)
        assert not trunk._original(x, input_budget=8 << 20)
        scope.is_recompute = True
        assert not trunk._original(x)
    assert not trunk._original(x)


def test_bound_parameter_is_read_live_and_storage_replacement_is_detected():
    w = torch.nn.Parameter(torch.tensor([3.0, 5.0]))
    segment = object.__new__(trunk._Segment)
    segment.bound = {1: (ref(w), w.data_ptr())}
    segment.dynamic = (0,)
    stage = torch.zeros(2)
    workspace = torch.zeros(2)
    segment.staging, segment.outputs = (stage,), (workspace,)
    segment.graph = SimpleNamespace(replay=lambda: workspace.copy_(stage * w))
    segment.stage_bytes = segment.bound_bytes = segment.output_bytes = 8
    stats = Counter()
    x = torch.tensor([2.0, -2.0])
    with torch.no_grad():
        assert segment.matches((x, w))
        (owned,) = segment.run((x, w), stats, None)
        assert torch.equal(owned, torch.tensor([6.0, -10.0]))
        assert owned.data_ptr() != workspace.data_ptr()
        w.add_(1)
        assert segment.matches((x, w))
        consumed = segment.run((x, w), stats, lambda y: y + 1)
        assert torch.equal(consumed, torch.tensor([9.0, -11.0]))
        assert torch.equal(owned, torch.tensor([6.0, -10.0]))
        assert stats == {"hit": 2, "staged_bytes": 16, "bound_bytes": 16, "cloned_bytes": 8, "borrowed_bytes": 8}
        # Same storage/different owner, then same owner/different storage.
        assert not segment.matches((x, torch.nn.Parameter(w.detach())))
        w.data = w.detach().clone()
        assert not segment.matches((x, w))


def _fake_device(monkeypatch):
    owner = SimpleNamespace(synchronize=lambda: None)
    memory = {"free": 9 << 30}
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda", 0)))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", lambda: object())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: owner)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for module in (trunk, decoder):
        monkeypatch.setattr(module, "memory_snapshot", lambda: Memory(80 << 30, memory["free"]))
    return owner, memory


def test_budget_retry_signature_limit_and_other_stream_rejection(monkeypatch):
    x = torch.zeros(1)
    owner, memory = _fake_device(monkeypatch)
    captures = []

    class Segment:
        def __init__(self, fn, inputs, stream, bound):
            captures.append(self)
            self.bound_bytes = 0

        def matches(self, inputs):
            return True

        def run(self, inputs, stats, consume):
            return self

    monkeypatch.setenv("HALO_OPT_HF_EXTENDED_GRAPHS", "1")
    monkeypatch.setattr(trunk, "_Segment", Segment)
    cache = trunk.TrunkGraphs()
    with torch.no_grad():
        memory["free"] = 4 << 30
        assert cache.run("attention", 0, (x,), None) is None
        memory["free"] = 9 << 30
        for _ in range(64):
            assert cache.run("attention", 0, (x,), None) is None
        for i in range(4):
            graph = cache.run("attention", i, (x,), None)
            assert graph is captures[i]
            assert cache.run("attention", i, (x,), None) is graph
        assert cache.run("attention", 4, (x,), None) is None
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: object())
        assert cache.run("attention", 0, (x,), None) is None
    assert len(captures) == 4
    assert cache.stats["reject_memory"] == 65
    assert cache.stats["reject_signature"] == cache.stats["reject_stream"] == 1
    cache.clear()
    assert not cache.devices


@pytest.mark.parametrize("crash", [False, True])
def test_decoder_residual_borrow_and_release(monkeypatch, crash):
    owner = object()
    recorded = []
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: owner)
    static_residual = torch.tensor([3.0, 8.0])
    static_normalized = torch.tensor([1.0, 2.0])
    pair = SimpleNamespace(ys=(static_residual, static_normalized), finished=SimpleNamespace(record=recorded.append))
    loan = decoder.BorrowedResidual(pair, SimpleNamespace(lock=Lock()))
    pair.lease = ref(loan)
    retained = []

    def mlp(x):
        assert pair.lease() is loan
        retained.append(x)
        if crash:
            raise ValueError("injected MLP failure")
        return x * 2, None

    if crash:
        with pytest.raises(ValueError, match="injected"):
            loan.add_mlp(mlp)
    else:
        output = loan.add_mlp(mlp)
        static_residual.zero_()
        assert torch.equal(output, torch.tensor([5.0, 12.0]))
    static_normalized.zero_()
    assert torch.equal(retained[0], torch.tensor([1.0, 2.0]))
    assert pair.lease is None and recorded == [owner]
    with pytest.raises(RuntimeError, match="consumed once"):
        loan.add_mlp(mlp)


def test_capture_failures_do_not_swallow_computation_errors():
    assert decoder.capture_rejected(RuntimeError("CUDA error: operation not permitted when stream is capturing"))
    assert not decoder.capture_rejected(RuntimeError("illegal memory access"))


def test_capture_binds_only_named_inputs(monkeypatch):
    owner = SimpleNamespace(wait_stream=lambda stream: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: owner)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: nullcontext())
    x = torch.ones(3, 2).T
    w = torch.nn.Parameter(torch.arange(3.0))
    seen = []

    def body(act, weight):
        seen.append((act, weight))
        return (act @ weight,)

    entry = trunk._Segment(body, (x, w), owner, (1,))
    assert entry.dynamic == (0,)
    assert len(seen) == 2
    for stage, bound in seen:
        assert stage.data_ptr() != x.data_ptr() and stage.is_contiguous() and torch.equal(stage, x)
        assert bound.data_ptr() == w.data_ptr() and not bound.requires_grad


def test_replay_signature_and_busy_lease(monkeypatch):
    x = torch.tensor([2.0])
    w = torch.nn.Parameter(torch.tensor([3.0]))
    owner, memory = _fake_device(monkeypatch)
    owner.wait_event = lambda event: None
    owner.wait_stream = lambda stream: None
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", list)
    monkeypatch.setenv("HALO_OPT_HF_EXTENDED_GRAPHS", "1")

    class Pair:
        def __init__(self, body, args):
            self.xs = tuple(t.clone().detach() for t in args)
            self.ys = tuple(torch.zeros_like(x) for _ in range(2))
            self.io_forward = decoder._bytes(self.xs), decoder._bytes(self.ys)
            self.forward_graph = SimpleNamespace(replay=self.produce, pool=lambda: 0)
            self.finished = SimpleNamespace(record=lambda *args: None, synchronize=lambda: None)
            self.lease = None
            self.retained = set()

        def produce(self):
            self.ys[0].copy_(self.xs[0] * self.xs[1])
            self.ys[1].copy_(self.xs[0] + self.xs[1])

    monkeypatch.setattr(decoder, "_Pair", Pair)
    cache = decoder.DecoderReplayGraphs()
    args = (x.requires_grad_(), w)
    forward = cache.run("one", None, args)
    assert torch.equal(forward[0], torch.tensor([6.0]))
    # The VJP hasn't consumed its pair. Another forward with this signature must decline.
    with torch.no_grad():
        assert cache.run("one", None, args, forward_only=True) is None
    del forward
    with torch.no_grad():
        # Original pass can have different requires_grad but all shapes/dtypes must match.
        loan = cache.run("one", None, (x.detach(), w.detach()), forward_only=True, borrow_residual=True)
        assert torch.equal(loan.add_mlp(lambda t: t), torch.tensor([11.0]))
        assert cache.run("one", None, (x.detach(),), forward_only=True) is None
        assert cache.stats["borrowed_bytes"] == 4
    # Distinct policy gets an independent private pool. Cap admission before allocating.
    assert cache.run("two", None, args) is not None
    assert cache.run("three", None, args) is None
    assert cache.stats["busy"] == 1
    cache.clear()


@pytest.mark.parametrize("admission", ["estimate", "footprint", "accepted"])
def test_trial_charges_graph_pool_once(monkeypatch, admission):
    x = torch.zeros(2, 11, 3, requires_grad=True)
    owner, _ = _fake_device(monkeypatch)
    owner.wait_event = lambda event: None
    monkeypatch.setenv("HALO_OPT_HF_LAYER_STATES", "1")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    allocated = iter([20, 52])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: next(allocated))
    estimate = decoder.segment_bytes(*x.shape[:2])
    segments = [{"device": 0, "segment_pool_id": 7, "total_size": estimate}]
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: segments)
    captures = []

    def pair(body, args):
        captures.append(args)
        return SimpleNamespace(
            forward_graph=SimpleNamespace(pool=lambda: 7), xs=args, state=args, lease=None,
            retained=set(), finished=SimpleNamespace(record=lambda: None, synchronize=lambda: None),
        )

    monkeypatch.setattr(decoder, "_Pair", pair)
    monkeypatch.setattr(decoder._Retained, "apply", lambda pair, cache, x: x)
    cache = decoder.DecoderReplayGraphs(segments=True)
    cache.trial = "capture"
    cache.pool_limit = 3 * estimate
    cache.capture_limit = estimate + {"estimate": -1, "footprint": 0, "accepted": x.nbytes}[admission]
    output = cache.run(("post",), None, (x,))
    assert len(captures) == int(admission != "estimate")
    if admission == "accepted":
        assert output is x
        assert cache.run(("post",), None, (x,)) is x
        assert cache.stats["capture_allocated"] == 32
        assert cache.pool_bytes[x.device] == estimate + x.nbytes
    else:
        assert output is None and not cache.stats["capture_allocated"]
        assert not sum(cache.pool_bytes.values())
    cache.clear()
    assert cache.trial is cache.capture_limit is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
