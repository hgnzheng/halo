"""The per-unit AdamW pipeline on CPU: unit coverage, stream and event order, and a 20-step bitwise comparison.

The side stream is lazy: work queued on it runs only when the caller's stream waits for its event or drains it, the
longest delay hardware could produce. A read of a parameter, a moment or a gradient that is not ordered after its
update therefore sees the old value, and the comparison with the single launch fails. The arithmetic is the CUDA
kernel's own (``adamw.cu`` built for the host, as ``test_cuda_adamw.py`` does)."""

import contextlib
import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

from halo.kernels.cuda_nvrtc import adamw
from halo.optimizers import adamw_bf16, pipelined_update
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.optimizers.pipelined_update import DrainUpdates, UpdatePipeline, forward_units
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

FAMILY = "nemotron_h"
STEPS = 20

_HARNESS = r"""
#include "adamw.cu"
using namespace clipped_adam;
extern "C" void host_deferred(const Row* rows, int count, Index tiles, const Hyper* h, const float* scale,
                              float expert_scale, const bool* skip) {
    if (!apply_step(0.f, skip)) return;
    float s = scale ? *scale : clip(0.f, 0.f);
    for (Index tile = 0; tile < tiles; ++tile) {
        const Row& r = locate(rows, count, tile);
        for (int t = 0; t < Threads; ++t)
            update(r, (tile - r.first) * Tile + 4 * t, (r.flags & 8) ? s * expert_scale : s, *h);
    }
}
"""


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("The CPU harness needs a C++ compiler")
    out = tmp_path_factory.mktemp("pipelined") / "host.so"
    subprocess.run(
        [
            compiler,
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-I",
            str(Path(adamw.__file__).parent),
            "-",
            "-o",
            str(out),
        ],
        input=_HARNESS,
        text=True,
        check=True,
    )
    fn = ctypes.CDLL(str(out)).host_deferred
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = None
    return fn


class Event:
    def __init__(self, stream, position):
        self.stream, self.position = stream, position


class Stream:
    def __init__(self, name, trace):
        self.name, self.trace, self.queue, self.done = name, trace, [], 0
        self.device = torch.device("cpu")

    def record_event(self):
        self.trace.append(("record", self.name, len(self.queue)))
        return Event(self, len(self.queue))

    def flush(self, upto):
        while self.done < upto:
            self.queue[self.done]()
            self.done += 1

    def wait_event(self, event):
        self.trace.append(("wait_event", self.name, event.stream.name, event.position))
        event.stream.flush(event.position)

    def wait_stream(self, other):
        self.trace.append(("wait_stream", self.name, other.name))
        other.flush(len(other.queue))


class Streams:
    """torch.cuda's stream API over two lazy CPU queues."""

    def __init__(self, monkeypatch, kernel):
        self.trace, self.capturing = [], False
        self.main, self.side = Stream("main", self.trace), Stream("side", self.trace)
        self.active = self.main
        self.recorded = []

        @contextlib.contextmanager
        def stream(s):
            previous, self.active = self.active, s
            try:
                yield
            finally:
                self.active = previous

        def launch(
            module,
            updates,
            rows,
            tiles,
            hparams,
            global_norm,
            skip,
            max_norm,
            *,
            deferred=False,
            scale=None,
            divisor=1,
            norm_only=False,
        ):
            assert deferred and global_norm is None and not norm_only
            table = torch.tensor(rows, dtype=torch.int64)
            h = torch.tensor(hparams, dtype=torch.float32)

            def run(keep=(updates, table, h, scale, skip)):
                kernel(
                    table.data_ptr(),
                    len(rows),
                    tiles,
                    h.data_ptr(),
                    None if scale is None else scale.data_ptr(),
                    1.0 / divisor,
                    None if skip is None else skip.data_ptr(),
                )

            self.trace.append(("launch", self.active.name, len(rows)))
            if self.active is self.side:
                self.side.queue.append(run)
            else:
                run()
            torch.autograd.graph.increment_version([t for u in updates for t in (u.param, u.exp_avg, u.exp_avg_sq)])
            return torch.zeros(())

        monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: self.active)
        monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: self.side)
        monkeypatch.setattr(torch.cuda, "stream", stream)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: self.capturing)
        monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: self.recorded.append((t, s.name)))
        monkeypatch.setattr(adamw, "_launch", launch)
        monkeypatch.setattr(adamw_bf16, "warmed", lambda name, tensor: object())


def _model(seed=0, **overrides):
    torch.manual_seed(seed)
    return tiny_family_model(TINY_MOE_FAMILIES[FAMILY], overrides=overrides).to(torch.bfloat16).train()


def _optimizer(model, pipelined):
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [(n, p) for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    rest = [(n, p) for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    groups = [
        {"params": [p for _, p in decay], "param_names": [n for n, _ in decay], "weight_decay": 0.1},
        {"params": [p for _, p in rest], "param_names": [n for n, _ in rest], "weight_decay": 0.0},
    ]
    opt = AdamWBF16(groups, lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    if pipelined:
        opt.update_pipeline = UpdatePipeline(model, params)
    return opt


def _train(model, opt, steps=STEPS, set_to_none=True, expert_divide=False):
    experts = [p for name, p in model.named_parameters() if ".experts." in name] if expert_divide else []
    if expert_divide:
        assert experts and opt.folds_expert_grad_divisor(experts, 8)
        if opt.update_pipeline:
            units = {opt.update_pipeline.unit_of(p) for p in experts}
            assert 0 not in units and len(units) > 1
    vocab = model.config.vocab_size
    generator = torch.Generator().manual_seed(1234)
    losses = []
    for step in range(steps):
        ids = torch.randint(0, vocab, (2, 16), generator=generator)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        losses.append(loss.detach().clone())
        # Compare an explicit divide before clipping with the same factor folded into the per-layer update.
        deferred = {id(p) for p in experts} if opt.update_pipeline else set()
        if deferred:
            opt.defer_expert_grad_divisor(deferred, 8, lambda: pytest.fail("unexpected fallback divide"))
        else:
            for p in experts:
                if p.grad is not None:
                    p.grad.mul_(0.125)
        norms = [
            (p.grad.float() * 0.125 if id(p) in deferred else p.grad.float()).norm()
            for p in model.parameters()
            if p.grad is not None
        ]
        norm = torch.linalg.vector_norm(torch.stack(norms))
        opt.defer_grad_scale((1.0 / (norm + 1e-6)).clamp(max=1.0))
        if step == 7:
            opt.skip_next_step_if(torch.tensor(True))
        opt.step()
        assert opt.pending_expert_grad_divisor == 1
        if step == 7:
            opt.settle_step(True)
        opt.zero_grad(set_to_none=set_to_none)
    return losses


def _snapshot(model, opt):
    # Both state dicts drain first.
    params = {k: v.clone() for k, v in model.state_dict().items()}
    state = opt.state_dict()["state"]
    moments = {(i, k): v.clone() for i, s in state.items() for k, v in s.items() if torch.is_tensor(v)}
    return params, moments


def _assert_equal(a, b):
    assert a.keys() == b.keys()
    bad = [k for k in a if not torch.equal(a[k], b[k])]
    assert not bad, f"{len(bad)} tensors differ, first {bad[0]}"


def _run(monkeypatch, kernel, pipelined, **kwargs):
    streams = Streams(monkeypatch, kernel)
    model = _model()
    opt = _optimizer(model, pipelined)
    losses = _train(model, opt, **kwargs)
    return streams, model, opt, losses


# ---------------------------------------------------------------- unit coverage


def test_every_trainable_parameter_lands_in_exactly_one_unit():
    model = _model()
    params = [p for p in model.parameters() if p.requires_grad]
    layers, units = forward_units(model, params)
    flat = [p for unit in units for p in unit]
    assert len(layers) == model.config.num_hidden_layers and len(units) == len(layers) + 1
    assert len(flat) == len(params) and {id(p) for p in flat} == {id(p) for p in params}
    for index, layer in enumerate(layers):
        own = {id(p) for p in layer.parameters()}
        assert own == {id(p) for p in units[index + 1]} - {id(p) for p in model.get_output_embeddings().parameters()}
    assert any(p is model.get_input_embeddings().weight for p in units[0])
    with pytest.raises(ValueError, match="twice"):
        forward_units(model, params + params[:1])


@pytest.mark.parametrize("tied", [True, False])
def test_head_joins_the_last_layer_unless_tied_to_the_embedding(tied):
    model = _model()
    embedding = model.get_input_embeddings().weight
    model.get_output_embeddings().weight = embedding if tied else nn.Parameter(embedding.detach().clone())
    head = model.get_output_embeddings().weight
    assert (head is model.get_input_embeddings().weight) is tied
    layers, units = forward_units(model, [p for p in model.parameters() if p.requires_grad])
    unit = next(i for i, u in enumerate(units) if any(p is head for p in u))
    assert unit == (0 if tied else len(layers))


def test_sharded_parameters_wait_at_the_root(monkeypatch):
    # FSDP2's all-gather streams read shards after waiting for the caller's stream once, at the root pre-forward.
    model = _model()
    layer_param = next(forward_units(model, list(model.parameters()))[0][1].parameters())

    class Sharded(type):
        def __instancecheck__(cls, obj):
            return obj is layer_param

    monkeypatch.setattr(pipelined_update, "DTensor", Sharded("DTensor", (), {}))
    _, units = forward_units(model, list(model.parameters()))
    assert any(p is layer_param for p in units[0]) and sum(len(u) for u in units) == len(list(model.parameters()))


# ---------------------------------------------------------------- stream and event order


def test_launch_order_events_and_record_stream(monkeypatch, kernel):
    streams = Streams(monkeypatch, kernel)
    model = _model()
    trace = streams.trace
    layers, _ = forward_units(model, list(model.parameters()))
    # Hooks registered before the pipeline, with prepend, stand in for FSDP2's pre-forward: the wait comes first.
    model.register_forward_pre_hook(lambda m, a: trace.append(("fsdp", 0)), prepend=True)
    for index, layer in enumerate(layers):
        layer.register_forward_pre_hook(lambda m, a, i=index: trace.append(("fsdp", i + 1)), prepend=True)
        forward = layer.forward
        layer.forward = lambda *a, i=index, f=forward, **k: (trace.append(("body", i + 1)), f(*a, **k))[1]
    opt = _optimizer(model, True)
    pipeline = opt.update_pipeline
    _train(model, opt, steps=1)
    launches = [e for e in trace if e[0] == "launch" and e[1] == "side"]
    assert len(launches) == len([e for e in trace if e[0] == "launch"]) == pipeline.units
    assert trace.index(("wait_stream", "side", "main")) < trace.index(launches[0])
    assert list(pipeline.pending) == list(range(pipeline.units))
    # Every gradient and the clip scale are pinned to the side stream before zero_grad drops them.
    assert all(name == "side" for _, name in streams.recorded)
    assert len({id(t) for t, _ in streams.recorded}) == len(streams.recorded) == sum(e[2] for e in launches) + 1
    positions = {unit: event.position for unit, event in pipeline.pending.items()}
    del trace[:]
    with torch.no_grad():
        model(input_ids=torch.zeros((1, 4), dtype=torch.long))
    for unit, position in positions.items():
        wait = trace.index(("wait_event", "main", "side", position))
        assert wait < trace.index(("fsdp", unit))
        if unit:
            assert trace.index(("fsdp", unit)) < trace.index(("body", unit))
    assert not pipeline.pending and streams.side.done == len(streams.side.queue)


def test_capture_defers_the_wait_to_the_next_forward(monkeypatch, kernel):
    streams = Streams(monkeypatch, kernel)
    model = _model()
    opt = _optimizer(model, True)
    _train(model, opt, steps=1)
    streams.capturing = True
    ids = torch.zeros((1, 4), dtype=torch.long)
    with torch.no_grad():
        model(input_ids=ids)
    assert len(opt.update_pipeline.pending) == opt.update_pipeline.units
    streams.capturing = False
    with torch.no_grad():
        model(input_ids=ids)
    assert not opt.update_pipeline.pending


def test_drain_before_state_dicts_fallback_and_in_place_zero_grad(monkeypatch, kernel):
    streams = Streams(monkeypatch, kernel)
    model = _model()
    opt = _optimizer(model, True)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    for drain in (
        lambda: model.state_dict(),
        lambda: opt.state_dict(),
        lambda: opt.zero_grad(set_to_none=False),
        lambda: model.load_state_dict(saved),
    ):
        _train(model, opt, steps=1)
        assert streams.side.done < len(streams.side.queue)
        drain()
        assert streams.side.done == len(streams.side.queue) and not opt.update_pipeline.pending
    # A step the checked kernel declines runs on the caller's stream: drain first.
    _train(model, opt, steps=1)
    monkeypatch.setattr(adamw_bf16, "unit_launches", lambda *args: None)
    loss = model(input_ids=torch.zeros((1, 4), dtype=torch.long), labels=torch.zeros((1, 4), dtype=torch.long)).loss
    loss.backward()
    opt.step()
    assert streams.side.done == len(streams.side.queue)


def test_callback_drains_before_eval_save_stop_and_train_end(monkeypatch, kernel):
    streams = Streams(monkeypatch, kernel)
    model = _model()
    opt = _optimizer(model, True)
    callback = DrainUpdates()

    class Control:
        should_evaluate = should_save = should_training_stop = False

    wrapped = type("AcceleratedOptimizer", (), {"optimizer": opt})()
    _train(model, opt, steps=1)
    callback.on_step_end(None, None, Control(), optimizer=wrapped)
    assert opt.update_pipeline.pending
    for flag in ("should_evaluate", "should_save", "should_training_stop"):
        control = Control()
        setattr(control, flag, True)
        _train(model, opt, steps=1)
        callback.on_step_end(None, None, control, optimizer=wrapped)
        assert not opt.update_pipeline.pending
    _train(model, opt, steps=1)
    callback.on_train_end(None, None, Control(), optimizer=wrapped)
    assert not opt.update_pipeline.pending and streams.side.done == len(streams.side.queue)


# ---------------------------------------------------------------- bitwise equality


@pytest.mark.parametrize("set_to_none,expert_divide", [(True, False), (False, False), (True, True)])
def test_twenty_steps_match_the_single_launch_bit_for_bit(monkeypatch, kernel, set_to_none, expert_divide):
    options = {"set_to_none": set_to_none, "expert_divide": expert_divide}
    _, ref_model, ref_opt, ref_losses = _run(monkeypatch, kernel, False, **options)
    reference = _snapshot(ref_model, ref_opt)
    streams, model, opt, losses = _run(monkeypatch, kernel, True, **options)
    # With set_to_none the run ends with the last update still queued and the state dicts drain it; an in-place
    # zero_grad drains every step (no overlap, same values).
    assert (streams.side.done < len(streams.side.queue)) is set_to_none
    pipelined = _snapshot(model, opt)
    assert all(torch.equal(a, b) for a, b in zip(ref_losses, losses, strict=True))
    _assert_equal(reference[0], pipelined[0])
    _assert_equal(reference[1], pipelined[1])
    # The skipped step launches too; the device flag suppresses its stores.
    assert sum(1 for e in streams.trace if e[0] == "launch") == STEPS * opt.update_pipeline.units


def test_the_comparison_catches_a_missing_wait(monkeypatch, kernel):
    _, ref_model, ref_opt, ref_losses = _run(monkeypatch, kernel, False, steps=3)
    monkeypatch.setattr(UpdatePipeline, "_waiter", lambda self, unit: lambda module, args: None)
    _, model, opt, losses = _run(monkeypatch, kernel, True, steps=3)
    assert not all(torch.equal(a, b) for a, b in zip(ref_losses, losses, strict=True))


def test_the_comparison_catches_a_missing_drain(monkeypatch, kernel):
    _, ref_model, ref_opt, _ = _run(monkeypatch, kernel, False, steps=3, set_to_none=False)
    reference = _snapshot(ref_model, ref_opt)
    monkeypatch.setattr(UpdatePipeline, "drain", lambda self: None)
    _, model, opt, _ = _run(monkeypatch, kernel, True, steps=3, set_to_none=False)
    params = {k: v.clone() for k, v in model.state_dict().items()}
    assert any(not torch.equal(reference[0][k], params[k]) for k in params)


def test_unit_tables_are_slices_of_the_single_table():
    generator = torch.Generator().manual_seed(5)

    def update(n, seed):
        p = torch.randn(n, generator=generator).bfloat16()
        return adamw.AdamTensor(
            p, torch.randn(n, generator=generator).bfloat16(), torch.zeros_like(p), torch.zeros_like(p), seed
        )

    units = [[update(1500, 1), update(0, 2)], [], [update(4096, 3), update(7, 4)], [update(1, 5)]]
    rows, tiles = adamw._descriptors([u for unit in units for u in unit])
    launches = adamw.unit_launches(object(), units, (0.9, 0.95, 0.1, 0.05, 1e-2, 1.0, 1e-8, 1.0), None, None, 1)
    assert [index for index, _ in launches] == [0, 2, 3]
    sliced = [row for _, launch in launches for row in launch.args[2]]
    assert [r[:5] + r[6:] for r in sliced] == [r[:5] + r[6:] for r in rows]
    assert sum(launch.args[3] for _, launch in launches) == tiles
    for _, launch in launches:
        assert launch.args[2][0][5] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
