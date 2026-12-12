"""Device clipping and mixed BF16/FP32 Adam updates after optimizer state initialization."""

import ctypes as C
import os
import subprocess
import sysconfig
import tempfile
from functools import cache
from pathlib import Path

import torch

from halo.kernels.cuda_nvrtc.runtime import cache_root, module

UNIT = "fused_clip_adamw"


@cache
def descriptor_writer():
    """Compile just the CPython pointer walk. Never persist or load a host executable from a shared cache."""
    root = cache_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        path = Path(directory) / "table.so"
        subprocess.run(
            [
                "cc",
                "-O1",
                "-shared",
                "-fPIC",
                "-I",
                sysconfig.get_path("include"),
                str(Path(__file__).with_name("descriptors.c")),
                "-o",
                str(path),
            ],
            env={**os.environ, "TMPDIR": os.getenv("TMPDIR") or directory},
            check=True,
            timeout=10,
        )
        writer = C.PyDLL(str(path)).describe
    writer.argtypes = [C.c_void_p, C.c_int] + [C.py_object] * 7
    writer.restype = C.py_object
    return writer


def _describe(groups, device, state=None, hashes=None, experts=None):
    capacity = sum(len(group if state is None else group["params"]) for group in groups)
    host = torch.empty((capacity + 1, 64), dtype=torch.uint8, device="cpu", pin_memory=True)
    result = descriptor_writer()(
        host.data_ptr(), capacity, groups, device, torch.bfloat16, torch.float32, state, hashes, experts
    )
    if result is None:
        return None
    count, tiles, step, params = result
    table = host[: count + 1].to(device, non_blocking=True)
    return table, count, C.c_uint64(tiles), step, params


def bucket_norms(buckets):
    """Return independent local sums of squares. The trainer retains its topology-specific reductions."""
    if not 0 < len(buckets) <= 5:
        return None
    first = next((items[0] for items in buckets.values() if items), None)
    lib = module(UNIT, first) if first is not None else None
    if lib is None or torch.cuda.is_current_stream_capturing():
        return None
    desc = _describe(list(buckets.values()), first.device)
    if desc is None:
        return None
    table, count, tiles, _, _ = desc
    blocks = min(tiles.value, 2048)
    partial = first.new_empty((len(buckets), blocks), dtype=torch.float32)
    out = partial.new_empty(len(buckets))
    lib.launch("norm_buckets", blocks, table, count, tiles, len(buckets), partial, out)
    return dict(zip(buckets, out.unbind(), strict=True))


def name_hashes(groups, index):
    first = next((group["params"][0] for group in groups if group["params"]), None)
    if first is not None and module(UNIT, first) is not None:
        return {name: index(name) for group in groups for name in group["param_names"]}
    return None


def try_step(optimizer, hparams, key, scale, skip, experts, divisor, window=None, *, torch_math=False):
    """Use Halo's step and rounding policy unless explicitly testing standard CUDA AdamW arithmetic."""
    groups = optimizer.param_groups
    first = next((group["params"][0] for group in groups if group["params"]), None)
    unit = "fused_clip_adamw_torch" if torch_math else UNIT
    lib = module(unit, first) if first is not None else None
    if lib is None or torch.cuda.is_current_stream_capturing():
        return False
    norm, limit = scale if isinstance(scale, tuple) else (scale, 0.0)
    if any(
        t is not None and (t.device != first.device or t.dtype != dtype or t.numel() != 1)
        for t, dtype in ((skip, torch.bool), (norm, torch.float32))
    ):
        return False
    desc = _describe(groups, first.device, optimizer.state, optimizer._cuda_hashes, experts)
    if desc is None:
        return False
    table, count, tiles, step, params = desc
    start = window.base + 1 if window else step
    rows = len(window.norms) if window else 1
    factors = [
        (*group["betas"], group["lr"], 0.0, group["eps"], group["weight_decay"], 0.0, 0.0)
        if torch_math
        else (*hparams(group, i), 1.0 - group["betas"][0], 1.0 - group["betas"][1])
        for i in range(start, start + rows)
        for group in groups
    ]
    hp = torch.tensor(factors, device="cpu", dtype=torch.float32, pin_memory=True).to(first.device, non_blocking=True)
    lib.launch(
        "clip_adamw",
        min(tiles.value, 2048),
        table,
        count,
        tiles,
        hp,
        len(groups),
        window.index if window else None,
        C.c_uint64(start),
        C.c_uint64(key),
        norm,
        float(limit),
        1.0 / divisor,
        skip,
    )
    torch.autograd.graph.increment_version(params)
    return True


def resolve_scale(scale):
    if isinstance(scale, tuple):
        norm, limit = scale
        return (limit / (norm + 1e-6)).nan_to_num_(nan=1.0).clamp_max_(1.0)
    return scale
