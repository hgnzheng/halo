"""Exercise module admission and worker-thread launches against a context-sensitive CUDA Driver."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from halo.kernels.cuda_nvrtc import runtime, startup

_EXPERTS = ("route", "combine", "scatter_grad", "glu", "rmsnorm_fwd", "rmsnorm_bwd", "rmsnorm_dw")


class Driver:
    """Fake handles belong to the context that loaded them. A context stack is local to each OS thread."""

    CUdevice_attribute = SimpleNamespace(CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH=95)
    CUstream = int

    def __init__(self):
        self.local = threading.local()
        self.lookups = []

    @property
    def stack(self):
        if not hasattr(self.local, "stack"):
            self.local.stack = [None]
        return self.local.stack

    def cuDevicePrimaryCtxRetain(self, device):  # noqa: N802
        return 0, device + 1

    def cuDevicePrimaryCtxRelease(self, device):  # noqa: N802
        return (0,)

    def cuCtxGetCurrent(self):  # noqa: N802
        return 0, self.stack[-1]

    def cuCtxPushCurrent(self, context):  # noqa: N802
        self.stack.append(context)
        return (0,)

    def cuCtxPopCurrent(self):  # noqa: N802
        return 0, self.stack.pop()

    def cuCtxGetDevice(self):  # noqa: N802
        return (0, self.stack[-1] - 1) if self.stack[-1] else (201, None)

    def cuModuleLoadData(self, binary):  # noqa: N802
        return (0, (self.stack[-1], binary)) if self.stack[-1] else (201, None)

    def cuModuleGetFunction(self, module, name):  # noqa: N802
        if module[0] != self.stack[-1]:
            return 201, None
        self.lookups.append(name.decode())
        return 0, (module[0], name)

    def cuDeviceGetAttribute(self, attr, device):  # noqa: N802
        return 0, int(device + 1 == self.stack[-1])

    def cuOccupancyMaxActiveBlocksPerMultiprocessor(self, function, threads, smem):  # noqa: N802
        return (0, 1) if function[0] == self.stack[-1] else (201, 0)

    def cuLaunchKernel(self, function, *args):  # noqa: N802
        return (0,) if function[0] == self.stack[-1] else (201,)

    cuLaunchCooperativeKernel = cuLaunchKernel


@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3), (12, 0)])
def test_probe_load_and_worker_launch_bind_the_rank_primary_context(monkeypatch, capability):
    d = Driver()
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=d))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=128))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=device.index + 1))
    monkeypatch.setattr(startup, "cuda_nvrtc_enabled", lambda: True)
    monkeypatch.setattr(runtime, "_warmed_modules", {})
    # Isolate the process-wide binary/module cache across pytest cases.
    runtime._load.cache_clear()
    startup._warm.cache_clear()

    def compile_binary(name, arch):
        assert arch == 10 * capability[0] + capability[1]
        return name.encode()

    monkeypatch.setattr(runtime, "compile_binary", compile_binary)
    with pytest.raises(RuntimeError, match="201"):
        runtime._check(d.cuModuleLoadData(b"experts"))

    def verify(name, device, module):
        assert module.module == (device.index + 1, name.encode())
        if name == "experts":
            # RMSNorm backward can run on another CPU thread even with device zero selected.
            def backward():
                assert d.stack == [None]
                with pytest.raises(RuntimeError, match="201"):
                    runtime._check(d.cuLaunchKernel(module.function("rmsnorm_bwd")))
                module.launch("rmsnorm_bwd", 1, 256, ())
                assert d.stack == [None]

            with ThreadPoolExecutor(max_workers=1) as pool:
                pool.submit(backward).result()
            module.launch("route", 1, 256, (), cooperative=True)

    monkeypatch.setattr(startup, "verify", verify)
    try:
        for rank in range(8):
            device = torch.device("cuda", rank)
            # The default rank starts unbound. Other ranks may already have a foreign context.
            d.stack[:] = [None if rank == 0 else 900 + rank]
            original_stack = list(d.stack)
            d.lookups.clear()
            monkeypatch.setattr(torch.cuda, "current_device", lambda device=device: device.index)
            startup.warm_experts(torch.device("cuda"), tuple)
            startup.warm_experts(device, tuple)

            assert d.stack == original_stack
            assert tuple(d.lookups) == (*_EXPERTS, "clip_adamw", "scaled_adamw")
            assert all((name, device) in runtime._warmed_modules for name in ("experts", "adamw"))
    finally:
        startup._warm.cache_clear()
        runtime._load.cache_clear()


def test_lookup_after_successful_load_does_not_depend_on_ambient_context(monkeypatch):
    d = Driver()
    device = torch.device("cuda", 0)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=d))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(multi_processor_count=128))
    monkeypatch.setitem(runtime.ep_sms, 0, 0)

    d.stack[:] = [1]
    module = runtime.Module(device, b"experts")
    assert module.module == (1, b"experts")
    d.stack[:] = [None]
    with pytest.raises(RuntimeError, match="201"):
        runtime._check(d.cuModuleGetFunction(module.module, b"route"))
    fn = module.function("route")
    assert fn == (1, b"route") and d.stack == [None]

    d.stack[:] = [9]
    with pytest.raises(RuntimeError, match="201"):
        runtime._check(d.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, 256, 0))
    assert module.capacity("route", 256) == 128
    assert d.stack == [9]


def test_failed_driver_operation_restores_caller_context():
    d = Driver()
    d.stack[:] = [99]
    module = object.__new__(runtime.Module)
    module.driver, module.context = d, 1
    with pytest.raises(RuntimeError, match="201"), module._current():
        runtime._check(d.cuModuleGetFunction((99, b"foreign module"), b"route"))
    assert d.stack == [99]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
