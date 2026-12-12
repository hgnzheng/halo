"""Offline CUDA compilation, stream ABI, and pointer-table guards without a CUDA context."""

import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from halo.entrypoints.qwen35_execution import resolve_qwen35_execution
from halo.kernels.cuda_nvrtc import adam, routing, runtime, startup
from halo.kernels.moe_permute import padded_gather_reduce
from halo.kernels.moe_route_sort import build_routing_sort_plan

_UNITS = sorted(p.stem for p in Path(runtime.__file__).parent.glob("*.cu")) + ["fused_clip_adamw_torch"]


@pytest.mark.parametrize("unit", _UNITS)
@pytest.mark.parametrize("arch", [90, 100, 103, 120])
def test_offline_cache_and_corruption(tmp_path, monkeypatch, unit, arch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    image = runtime.binary(unit, arch)
    if arch in runtime.compiler()[2]:
        assert image.startswith(b"\x7fELF")
    else:
        assert b".target sm_" in image
    (path,) = list((tmp_path / "halo_nvrtc").glob("*.cubin" if arch in runtime.compiler()[2] else "*.ptx"))
    with monkeypatch.context() as m:
        m.setattr(runtime, "_compile", lambda *args: pytest.fail("cache miss"))
        assert runtime.binary(unit, arch) == image
    path.write_bytes(b"short")
    assert runtime.binary(unit, arch) == image


def test_forward_compatible_ptx(monkeypatch, tmp_path):
    lib, version, targets = runtime.compiler()
    monkeypatch.setattr(runtime, "compiler", lambda: (lib, version, tuple(t for t in targets if t <= 100)))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    assert b".target sm_100" in runtime.binary("fused_clip_adamw", 103)


def test_launch_uses_current_stream_and_full_width_pointers(monkeypatch):
    stream = 2**39 + 5
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=stream))
    launches = []
    x = torch.tensor([1.0])

    def launch(fn, grid, y, z, block, by, bz, shared, handle, args, extra):
        launches.append((fn, grid, block, handle))
        assert ctypes.c_void_p.from_address(args[0]).value == x.data_ptr()
        assert ctypes.c_int.from_address(args[1]).value == -7
        assert ctypes.c_float.from_address(args[2]).value == 0.25
        assert ctypes.c_void_p.from_address(args[3]).value is None
        assert ctypes.c_uint64.from_address(args[4]).value == 2**40
        return 0

    loaded = runtime.Module.__new__(runtime.Module)
    loaded.device = 1
    loaded.functions = {"sum": 42}
    loaded.driver = SimpleNamespace(cuLaunchKernel=launch)
    for n in (0, 37):
        loaded.launch("sum", n, x, -7, 0.25, None, ctypes.c_uint64(2**40), threads=128)
    assert launches == [(42, 37, 128, stream)]


def test_no_compile_during_capture_or_without_driver(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(runtime, "_load", lambda *args: pytest.fail("attempted a load during capture"))
    assert not runtime.warm(torch.device("cuda"), *_UNITS)

    def missing(*args):
        raise OSError("driver unavailable")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(runtime, "_load", missing)
    assert not runtime.warm(torch.device("cuda"), *_UNITS)


def test_scratch_cache_without_jit_settings(monkeypatch, tmp_path):
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    assert runtime.cache_root() == tmp_path.resolve() / "halo_nvrtc"


def test_toolkit_scratch_without_cache_overrides(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime, "os", SimpleNamespace(getenv=lambda _: None))
    monkeypatch.setattr(runtime, "data_path", lambda name: str(tmp_path / name))
    assert runtime.cache_root() == tmp_path / "halo_nvrtc"


def test_descriptor_walk_checks_every_shard_before_mutation(monkeypatch, tmp_path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    p, q = (torch.nn.Parameter(torch.zeros(8)) for _ in range(2))
    state = {x: {"step": 3, "exp_avg": torch.zeros_like(x), "exp_avg_sq": torch.zeros_like(x)} for x in (p, q)}
    host = torch.empty((3, 8), dtype=torch.int64)
    groups = [{"params": [p, q], "param_names": ["p", "q"]}]
    args = (host.data_ptr(), 2, groups, p.device, torch.bfloat16, torch.float32, state, {"p": 8, "q": 9}, {id(q)})
    write = adam.descriptor_writer()
    p.grad = torch.ones_like(p)
    q.grad = torch.ones(16)[::2]
    assert write(*args) is None and state[p]["step"] == 3
    q.grad = torch.ones_like(q)
    n, tiles, step, params = write(*args)
    assert (n, tiles, step) == (2, 2, 4)
    assert params[0] is p and params[1] is q
    assert host[:, 1].tolist() == [p.grad.data_ptr(), q.grad.data_ptr(), 0]
    assert host[:, 5].tolist() == [0, 1, 0]
    assert host[:, 7].tolist() == [3 << 32, 7 << 32, 0]
    q.grad = None
    p.grad = torch.zeros_like(p)
    assert write(*args)[:3] == (1, 1, 5)
    assert host[0, 1] == p.grad.data_ptr() and state[q]["step"] == 5


@pytest.mark.parametrize("mode", [None, "0", "1", "auto"])
def test_cuda_policy(monkeypatch, mode):
    key = "HALO_CUDA_NVRTC"
    if mode is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, mode)
    for hopper in (True, False):
        assert resolve_qwen35_execution(1173, 2, hopper=hopper)[key] == (mode != "0")
    for opt_in in ("HALO_OPT_HF_FP8_MOE", "HALO_OPT_HF_FP8_DISPATCH"):
        with monkeypatch.context() as m:
            m.setenv(opt_in, "1")
            assert not resolve_qwen35_execution(1173, 2)[key]


@pytest.mark.parametrize(
    "failure,peer,expected",
    [
        (None, (1, 1), {routing.UNIT, adam.UNIT}),
        ("compiler", (1, 1), set()),
        ("routing", (1, 1), {adam.UNIT}),
        ("descriptor", (1, 1), {routing.UNIT}),
        (None, (1, 0), {routing.UNIT}),
        ("descriptor", (0, 1), set()),
    ],
)
def test_collective_startup(monkeypatch, failure, peer, expected):
    monkeypatch.setattr(runtime, "_active", {})
    votes = iter(peer)

    def agree(values):
        assert not runtime._active
        return [min(values[0], next(votes))]

    def load(device, unit):
        if failure == "compiler":
            raise OSError("NVRTC unavailable")
        return {unit: object()}

    def route(device):
        assert list(runtime._active) == [routing.UNIT]
        if failure == "routing":
            raise AssertionError("mismatched sort")

    def update(device):
        assert list(runtime._active) == [adam.UNIT]
        if failure == "descriptor":
            raise OSError("cc unavailable")

    monkeypatch.setattr(startup, "warm", load)
    monkeypatch.setattr(startup, "_verify_routing", route)
    monkeypatch.setattr(startup, "_verify_adam", update)
    assert startup.warm_training(agree) == bool(expected)
    assert set(runtime._active) == expected
    assert next(votes, None) is None


def test_route_probe_checks_maps_and_numerics(monkeypatch):
    def sort(ids, experts, valid, message):
        plan = build_routing_sort_plan(ids, experts, tuple(int((ids == i).sum()) for i in range(experts)))
        return *plan[:4], plan.sorted_slots.int(), plan.destinations.int()

    def backward(dy, x, w, idx, raw):
        return dy[idx] * w[:, None], (dy[idx].float() * x).sum(1)

    def load(ids, size, counter):
        counts = ids.bincount(minlength=size).float()
        return counts if counter is None else counter.add_(counts)

    monkeypatch.setattr(routing, "expert_load", load)
    monkeypatch.setattr(routing, "sort_slots", sort)
    monkeypatch.setattr(routing, "gather_tokens", lambda x, idx, w, slots: (x[idx], w[slots].bfloat16()))
    monkeypatch.setattr(routing, "combine", padded_gather_reduce)
    monkeypatch.setattr(routing, "combine_grad", backward)
    startup._verify_routing("cpu")
    monkeypatch.setattr(routing, "combine_grad", lambda *args: (torch.zeros_like(args[1]), None))
    with pytest.raises(AssertionError):
        startup._verify_routing("cpu")


def test_optimizer_probe_checks_clipping_and_skips(monkeypatch):
    def norms(buckets):
        return {
            key: sum((g.float().square().sum() for g in grads), torch.tensor(0.0)) for key, grads in buckets.items()
        }

    def update(opt, factors, key, scale, skip, experts, divisor):
        if skip and respect_skip:
            return True
        for group in opt.param_groups:
            b1, b2, rate, correction, eps, decay = factors(group, 1)
            for p in group["params"]:
                g = p.grad * adam.resolve_scale(scale) / (divisor if id(p) in experts else 1)
                m = opt.state[p]["exp_avg"].lerp_(g, 1 - b1)
                v = opt.state[p]["exp_avg_sq"].mul_(b2).addcmul_(g, g, value=1 - b2)
                p.mul_(decay).addcdiv_(m, v.sqrt() / correction + eps, value=-rate)
        return True

    monkeypatch.setattr(adam, "bucket_norms", norms)
    monkeypatch.setattr(adam, "try_step", update)
    respect_skip = True
    startup._verify_adam("cpu")
    respect_skip = False
    with pytest.raises(AssertionError):
        startup._verify_adam("cpu")


def test_unweighted_load_uses_two_launches_and_reuses_counter(monkeypatch):
    calls = []

    def launch(name, blocks, *args):
        calls.append((name, blocks, args))
        if name == "histogram":
            ids, hist, n, experts = args
            assert n == ids.numel() and hist.shape == (experts, blocks)
            for i, part in enumerate(ids.flatten().split(256)):
                hist[:, i] = part.bincount(minlength=experts)
        else:
            hist, out, _, _, fresh = args
            counts = hist.sum(1).float()
            out.copy_(counts if fresh else out + counts)

    monkeypatch.setattr(routing, "module", lambda *args: SimpleNamespace(launch=launch))
    ids = torch.arange(33 * 8).view(33, 8) % 256
    counter = routing.expert_load(ids, 256, None)
    expected = ids.flatten().bincount(minlength=256).float()
    assert torch.equal(counter, expected)
    assert routing.expert_load(ids, 256, counter) is counter
    assert torch.equal(counter, expected * 2)
    assert routing.expert_load(ids.T, 256, None) is None
    assert routing.expert_load(ids, 257, None) is None
    assert routing.expert_load(ids, 256, counter.double()) is None
    assert [(name, blocks) for name, blocks, _ in calls] == [("histogram", 2), ("add_load", 32)] * 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
