"""Compile header-free CUDA at setup and retain the loaded functions for graph replay."""

import ctypes as C
import fcntl
import hashlib
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

logger = logging.getLogger(__name__)
_root = Path(__file__).parent
_active = {}
_ptr = C.c_void_p


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} returned {code}")


@cache
def compiler():
    """Return the compiler, its version and the native architectures it supports."""
    for name in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"):
        try:
            lib = C.CDLL(name)
            break
        except OSError:
            continue
    else:
        raise OSError("Install CUDA NVRTC to compile the optional kernels")
    major, minor, n = C.c_int(), C.c_int(), C.c_int()
    _check(lib.nvrtcVersion(C.byref(major), C.byref(minor)), "nvrtcVersion")
    _check(lib.nvrtcGetNumSupportedArchs(C.byref(n)), "nvrtcGetNumSupportedArchs")
    arch = (C.c_int * n.value)()
    _check(lib.nvrtcGetSupportedArchs(arch), "nvrtcGetSupportedArchs")
    return lib, (major.value, minor.value), tuple(arch)


def _compile(source, options, kind):
    lib = compiler()[0]
    program = _ptr()
    _check(lib.nvrtcCreateProgram(C.byref(program), source, b"halo.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        args = (C.c_char_p * len(options))(*options)
        error = lib.nvrtcCompileProgram(program, len(args), args)
        if error:
            size = C.c_size_t()
            lib.nvrtcGetProgramLogSize(program, C.byref(size))
            log = C.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, log)
            raise RuntimeError(f"NVRTC error {error}: {log.value.decode(errors='replace')}")
        size = C.c_size_t()
        _check(getattr(lib, f"nvrtcGet{kind}Size")(program, C.byref(size)), "NVRTC output size")
        data = C.create_string_buffer(size.value)
        _check(getattr(lib, f"nvrtcGet{kind}")(program, data), "NVRTC output")
        return data.raw
    finally:
        lib.nvrtcDestroyProgram(C.byref(program))


def cache_root():
    for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "XDG_CACHE_HOME"):
        if value := os.getenv(key):
            path = Path(value).resolve()
            if not path.is_relative_to(Path("/tmp")):
                return path / "halo_nvrtc"
    return None


def source_code(unit):
    prefix = b""
    if unit == "fused_clip_adamw_torch":
        # Specialize at compile time to keep the training kernel free of unused rounding branches.
        prefix, unit = b"#define STANDARD_ADAMW 1\n", "fused_clip_adamw"
    return prefix + (_root / "primitives.cuh").read_bytes() + b"\n" + (_root / (unit + ".cu")).read_bytes()


def binary(unit, sm, *, refresh=False):
    """Return native cubin or forward-compatible PTX, with no driver dependency."""
    source = source_code(unit)
    _, version, targets = compiler()
    if sm < 90:
        raise ValueError("The vector kernels require SM90 or newer")
    if sm in targets:
        kind, target = "CUBIN", f"sm_{sm}"
    else:
        kind, target = "PTX", f"compute_{max(t for t in targets if t <= sm)}"
    options = (b"--std=c++17", b"--fmad=false", f"--gpu-architecture={target}".encode())
    if version >= (13, 0) and kind == "CUBIN":
        options += (b"--Ofast-compile=min",)
    digest = hashlib.sha256(source + repr((divmod(sm, 10), version, options)).encode()).hexdigest()
    root = cache_root()
    if root is None:
        return _compile(source, options, kind)
    path = root / (digest + "." + kind.lower())
    # Serialize cold builds across local training processes. Cache readers see complete files only.
    data = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not refresh and path.exists():
                raw = path.read_bytes()
                if len(raw) > 32 and raw[:32] == hashlib.sha256(raw[32:]).digest():
                    return raw[32:]
            data = _compile(source, options, kind)
            temp = path.with_suffix(f".{os.getpid()}.{id(data)}.part")
            with temp.open("xb") as output:
                output.write(hashlib.sha256(data).digest())
                output.write(data)
            temp.replace(path)
    except OSError as exc:
        logger.warning("CUDA cache unavailable, using memory only: %s", exc)
    return data if data is not None else _compile(source, options, kind)


@cache
def _driver():
    driver = C.CDLL("libcuda.so.1")
    _check(driver.cuInit(0), "cuInit")
    driver.cuLaunchKernel.argtypes = [_ptr] + [C.c_uint] * 7 + [_ptr, C.POINTER(_ptr), C.POINTER(_ptr)]
    return driver


def _argument(value):
    if value is None:
        return _ptr()
    if type(value) is int:
        return C.c_int(value)
    if type(value) is float:
        return C.c_float(value)
    if hasattr(value, "data_ptr"):
        return _ptr(value.data_ptr())
    return value


class Module:
    def __init__(self, unit, device, data):
        self.device = device
        self.driver = _driver()
        self.handle = _ptr()
        _check(self.driver.cuModuleLoadDataEx(C.byref(self.handle), data, 0, None, None), "cuModuleLoadDataEx")
        self.functions = {}
        for symbol in re.findall(rb'extern "C" __global__ void (\w+)\(', source_code(unit)):
            fn = _ptr()
            _check(self.driver.cuModuleGetFunction(C.byref(fn), self.handle, symbol), symbol)
            _check(self.driver.cuFuncLoad(fn), "cuFuncLoad")
            self.functions[symbol.decode()] = fn
        if not self.functions:
            raise RuntimeError(f"No CUDA entry points in {unit}")

    def launch(self, name, blocks, *args, threads=256):
        if blocks == 0:
            return
        # Driver arguments point to host storage for the duration of cuLaunchKernel.
        grid = blocks if isinstance(blocks, tuple) else (blocks, 1, 1)
        values = [_argument(v) for v in args]
        argv = (_ptr * len(values))(*(C.addressof(v) for v in values))
        stream = sys.modules["torch"].cuda.current_stream(self.device).cuda_stream
        _check(self.driver.cuLaunchKernel(self.functions[name], *grid, threads, 1, 1, 0, stream, argv, None), name)


@cache
def _load(pid, device, unit, data):
    return Module(unit, device, data)


@cache
def _image(pid, unit, sm):
    return binary(unit, sm)


def build_modules(sm, units, prepare=None):
    """Overlap independent offline builds. Keep all driver calls on the caller's CUDA context."""
    prepare = prepare or {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        helpers = {name: workers.submit(fn) for name, fn in prepare.items()}
        builds = {name: workers.submit(_image, os.getpid(), name, sm) for name in units}
        images = {}
        for name, result in builds.items():
            try:
                if name in helpers:
                    helpers[name].result()
                images[name] = result.result()
            except Exception as exc:
                logger.warning("Cannot build %s: %s", name, exc)
        return images


def warm(device, *units, prepare=None):
    """Resolve all entry points before any capture. Call on the rank's current device."""
    if "torch" not in sys.modules:
        return {}
    cuda = sys.modules["torch"].cuda
    if device.type != "cuda" or not cuda.is_available():
        return {}
    try:
        if cuda.is_current_stream_capturing():
            return {}
        index = cuda.current_device()
        if device.index not in (None, index):
            return {}
        major, minor = cuda.get_device_capability(index)
        sm = 10 * major + minor
        if sm not in (90, 100, 103, 120):
            return {}
        modules = {}
        for unit, data in build_modules(sm, units, prepare).items():
            try:
                modules[unit] = _load(os.getpid(), index, unit, data)
            except Exception as exc:
                logger.warning("Cannot load %s: %s", unit, exc)
        return modules
    except Exception as exc:
        logger.warning("CUDA warmup failed, retaining the original kernels: %s", exc)
        return {}


def activate(modules):
    _active.clear()
    _active.update(modules)


def module(unit, tensor):
    candidate = _active.get(unit)
    if (
        candidate is not None
        and tensor.is_cuda
        and candidate.device == tensor.device.index
        and sys.modules["torch"].cuda.current_device() == candidate.device
    ):
        return candidate
    return None


def aligned(tensor, *others):
    return all(t.device == tensor.device and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (tensor, *others))
