"""Offline CUDA compilation, stream ABI, and pointer-table guards without a CUDA context."""

import ctypes
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from halo.kernels.cuda_nvrtc import adam, runtime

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
        launches.append((fn, grid, y, z, block, handle))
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
    for n in (0, 37, (37, 5, 2)):
        loaded.launch("sum", n, x, -7, 0.25, None, ctypes.c_uint64(2**40), threads=128)
    assert launches == [(42, 37, 1, 1, 128, stream), (42, 37, 5, 2, 128, stream)]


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
    monkeypatch.setattr(runtime, "build_modules", lambda *args: {"test": b"binary"})
    monkeypatch.setattr(runtime, "_load", missing)
    assert not runtime.warm(torch.device("cuda"), *_UNITS)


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


@pytest.mark.parametrize("mode,enabled", [(None, True), ("auto", True), ("1", True), ("0", False), ("off", False)])
def test_cuda_policy(monkeypatch, mode, enabled):
    if mode is None:
        monkeypatch.delenv("HALO_CUDA_NVRTC", raising=False)
    else:
        monkeypatch.setenv("HALO_CUDA_NVRTC", mode)
    assert adam.requested() == enabled


@pytest.mark.parametrize("sm", [80, 90, 100, 103, 110, 120])
def test_target_filter_without_context(monkeypatch, sm):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: divmod(sm, 10))
    monkeypatch.setattr(runtime, "build_modules", lambda arch, *args: {"test": arch})
    monkeypatch.setattr(runtime, "_load", lambda pid, index, name, data: data)
    assert runtime.warm(torch.device("cuda"), "test") == ({"test": sm} if sm in (90, 100, 103, 120) else {})


@pytest.mark.parametrize("error", [False, True])
def test_probe_once_and_collective_veto(monkeypatch, error):
    calls = []

    class Loaded:
        device = 0

    modules = {"test": Loaded(), "fused_clip_adamw": Loaded()}

    def probe(device):
        calls.append(device)
        return True

    def fail(device):
        calls.append(device)
        if error:
            raise RuntimeError("load failed")
        return False

    monkeypatch.setattr(runtime, "_active", {})
    monkeypatch.setattr(adam, "warm", lambda device, *units, prepare: modules)
    monkeypatch.setattr(adam, "_check_adam", fail)
    try:
        assert adam.warm_training("test", probe, lambda values: values)
        assert runtime._active == {"test": modules["test"]}
        assert not adam.warm_training("test", probe, lambda values: [0, 0])
        assert runtime._active == {}
        assert calls == [torch.device("cuda", 0)] * 2
    finally:
        adam._verified.cache_clear()


def test_one_bad_compiler_preserves_independent_module(monkeypatch):
    def broken():
        raise OSError("missing C compiler")

    def compile_image(pid, unit, sm):
        if unit == "broken":
            raise RuntimeError("source error")
        return b"valid"

    monkeypatch.setattr(runtime, "_image", compile_image)
    result = runtime.build_modules(90, ("valid", "broken", "adam"), {"adam": broken})
    assert result == {"valid": b"valid"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
