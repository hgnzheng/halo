"""Compile CUDA sources offline or load them once per PyTorch device. Launch on its current stream."""

import ctypes
import fcntl
import hashlib
import logging
import os
import tempfile
from contextvars import ContextVar
from functools import cache
from pathlib import Path

import torch

logger = logging.getLogger(__name__)
_SOURCES = Path(__file__).parent
_warmed_modules = {}
_candidate = ContextVar("cuda_candidate", default=None)
_reserved_sms_provider = None


def register_reserved_sms_provider(provider) -> None:
    """Register a zero-arg callable returning SMs reserved for concurrent comm kernels (e.g., DeepEP)."""
    global _reserved_sms_provider
    _reserved_sms_provider = provider


def reserved_sms() -> int:
    return max(0, int(_reserved_sms_provider())) if _reserved_sms_provider is not None else 0


def _check(result):
    status, *values = result
    if int(status):
        raise RuntimeError(f"CUDA returned {status!r}")
    return values[0] if len(values) == 1 else tuple(values)


def _compile(nvrtc, name, source, options, fmt):
    prog = _check(nvrtc.nvrtcCreateProgram(source, name.encode(), 0, [], []))
    try:
        (status,) = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        if int(status):
            log = b" " * _check(nvrtc.nvrtcGetProgramLogSize(prog))
            _check(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(f"{status!r} {log.decode(errors='replace')}")
        size = _check(getattr(nvrtc, "nvrtcGet" + fmt + "Size")(prog))
        binary = b" " * size
        _check(getattr(nvrtc, "nvrtcGet" + fmt)(prog, binary))
        return binary
    finally:
        _check(nvrtc.nvrtcDestroyProgram(prog))


def compile_binary(name, arch, *, ptx=False, use_cache=True):
    """Build an SM-specific cubin or compute-specific PTX without initializing a CUDA context."""
    from cuda.bindings import nvrtc  # noqa: PLC0415 - optional CUDA toolkit

    if name not in ("experts", "adamw") or not str(arch).removesuffix("a").isdigit():
        raise ValueError("Unknown source or architecture")
    source = (_SOURCES / f"{name}.cu").read_bytes()
    include = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include"
    fmt, target = ("PTX", "compute") if ptx else ("CUBIN", "sm")
    options = [
        b"--std=c++17",
        f"--gpu-architecture={target}_{arch}".encode(),
        b"--fmad=false",
        f"-I{include}".encode(),
        f"-I{include}/cccl".encode(),
    ]
    version = _check(nvrtc.nvrtcVersion())
    if name == "experts" and not ptx and version >= (13, 0):
        options.append(b"--Ofast-compile=min")
    root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.environ.get("TRITON_CACHE_DIR")
    if not use_cache or not root:
        return _compile(nvrtc, name, source, options, fmt)
    header = include / "cuda.h"
    stamp = header.stat().st_mtime_ns if header.exists() else 0
    digest = hashlib.sha256(source + repr((version, stamp, options)).encode()).hexdigest()
    folder = Path(root) / "halo_nvrtc"
    path = folder / f"{name}-{digest}.{fmt.lower()}"
    folder.mkdir(parents=True, exist_ok=True)
    # All local ranks may warm the same image together. Publish complete binaries only.
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            data = path.read_bytes()
            if (ptx and data.endswith(b"\0")) or (not ptx and data.startswith(b"\x7fELF")):
                return data
        data = _compile(nvrtc, name, source, options, fmt)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            out.write(data)
        os.replace(out.name, path)
        return data


def _argument(x, device):
    if isinstance(x, torch.Tensor):
        if x.device != device:
            raise ValueError("CUDA argument on wrong device")
        return ctypes.c_void_p(x.data_ptr())
    if x is None:
        return ctypes.c_void_p()
    if isinstance(x, int):
        if not -(1 << 31) <= x < (1 << 31):
            raise OverflowError("Pass a ctypes 64-bit value for wide arguments")
        return ctypes.c_int(x)
    if isinstance(x, float):
        return ctypes.c_float(x)
    return x


class Module:
    """Keep the driver module alive for graph replay and cache kernel handles by entry name."""

    def __init__(self, device, binary):
        from cuda.bindings import driver  # noqa: PLC0415 - optional CUDA driver

        self.driver = driver
        self.device = device
        self.module = _check(driver.cuModuleLoadData(binary))
        self._functions = {}
        self._capacities = {}
        self._sm_count = None

    def function(self, name):
        if name in self._functions:
            return self._functions[name]
        with torch.cuda.device(self.device):
            fn = _check(self.driver.cuModuleGetFunction(self.module, name.encode()))
            self._functions[name] = fn
            return fn

    def capacity(self, name, threads):
        key = (name, threads)
        per_sm = self._capacities.get(key)
        if per_sm is None:
            d = self.driver
            with torch.cuda.device(self.device):
                dev = _check(d.cuCtxGetDevice())
                attr = d.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH
                if not _check(d.cuDeviceGetAttribute(attr, dev)):
                    return 0
                per_sm = _check(d.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.function(name), threads, 0))
            self._capacities[key] = per_sm
        if not per_sm:
            return 0
        sm_count = getattr(self, "_sm_count", None)
        if sm_count is None:
            sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
            self._sm_count = sm_count
        if sm_count <= 0:
            return 0
        return per_sm * max(1, sm_count - reserved_sms())

    def launch(self, name, blocks, threads, args, *, cooperative=False):
        if blocks <= 0:
            raise ValueError("Expected a nonempty grid")
        d = self.driver
        values = [_argument(x, self.device) for x in args]
        params = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        with torch.cuda.device(self.device):
            stream = d.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
            config = (self.function(name), blocks, 1, 1, threads, 1, 1, 0, stream, ctypes.addressof(params))
            if cooperative:
                if blocks > self.capacity(name, threads):
                    raise ValueError("Grid exceeds cooperative launch capacity")
                _check(d.cuLaunchCooperativeKernel(*config))
            else:
                _check(d.cuLaunchKernel(*config, 0))


@cache
def _load(name, device):
    try:
        with torch.cuda.device(device):
            major, minor = torch.cuda.get_device_capability(device)
            binary = compile_binary(name, 10 * major + minor)
            return Module(device, binary)
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("CUDA module %s unavailable on %s, retaining native operations (%s)", name, device, exc)
        return None


def load_module(name, device):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _load(name, device)


def check_module(name, device, module, verify):
    """Limit probe access to this context until the numerical check succeeds."""
    token = _candidate.set((name, device, module))
    try:
        verify(name, device, module)
    finally:
        _candidate.reset(token)


def publish(name, device, module):
    _warmed_modules[name, device] = module


def unpublish(name, device):
    _warmed_modules.pop((name, device), None)


def check_and_publish(name, device, module, verify):
    """Limit probe access to this context until the numerical check succeeds."""
    check_module(name, device, module, verify)
    publish(name, device, module)


def warmed(name, tensor):
    module = _warmed_modules.get((name, tensor.device))
    if module is None:
        probe = _candidate.get()
        if probe is not None and probe[:2] == (name, tensor.device):
            return probe[2]
    return module
