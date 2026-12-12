"""Device clipping and mixed BF16/FP32 Adam updates after optimizer state initialization."""

import ctypes as C
import logging
import os
import subprocess
import sysconfig
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

from halo.env import env_flag, env_str
from halo.kernels.cuda_nvrtc.runtime import activate, module, warm

logger = logging.getLogger(__name__)
_UNIT = "fused_clip_adamw"


@cache
def descriptor_writer():
    """Compile just the CPython pointer walk. Never persist or load a host executable from a shared cache."""
    # A cache is optional. The library is private to the process even on a noexec scratch mount.
    with os.fdopen(os.memfd_create("halo_descriptors"), "wb") as library:
        path = f"/proc/self/fd/{library.fileno()}"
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
            pass_fds=(library.fileno(),),
            env={**os.environ, "TMPDIR": os.getenv("TMPDIR") or "/dev/shm"},
            check=True,
            timeout=10,
        )
        writer = C.PyDLL(str(path)).describe
    writer.argtypes = [C.c_void_p, C.c_int] + [C.py_object] * 7
    writer.restype = C.py_object
    return writer


def requested():
    """Resolve the auto policy inside the model's BF16 eligibility gate."""
    name = "HALO_CUDA_NVRTC"
    return env_str(name, "auto").strip().lower() == "auto" or env_flag(name, True)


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
    lib = module(_UNIT, first) if first is not None else None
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
    if first is not None and module(_UNIT, first) is not None:
        return {name: index(name) for group in groups for name in group["param_names"]}
    return None


def try_step(optimizer, hparams, key, scale, skip, experts, divisor, window=None, *, torch_math=False):
    """Use Halo's step and rounding policy unless explicitly testing standard CUDA AdamW arithmetic."""
    groups = optimizer.param_groups
    first = next((group["params"][0] for group in groups if group["params"]), None)
    unit = "fused_clip_adamw_torch" if torch_math else _UNIT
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


@torch.no_grad()
def _check_adam(device):
    # Use exactly representable updates in both storage formats, including a partial tile.
    p, q = (torch.ones(1025, device=device, dtype=d) for d in (torch.bfloat16, torch.float32))
    p.grad, q.grad = torch.full_like(p, 2), torch.full_like(q, 4)
    sums = bucket_norms({"local": [p.grad], "expert": [q.grad], "empty": []})
    if sums is None:
        return False
    state = {x: {"step": 1, "exp_avg": torch.zeros_like(x), "exp_avg_sq": torch.ones_like(x)} for x in (p, q)}
    group = {"params": [p, q], "param_names": ["p", "q"], "betas": (0.5, 0.5)}
    opt = SimpleNamespace(param_groups=[group], state=state, _cuda_hashes={"p": 7, "q": 11})
    norm = p.new_full((), 64, dtype=torch.float32)

    def factors(group, step):
        return (*group["betas"], 0.25, 1.0, 1.0, 1.0)

    if not try_step(opt, factors, 37, (norm, 32.0), None, {id(q)}, 2):
        return False
    checks = [sums["local"] == 4 * p.numel(), sums["expert"] == 16 * q.numel(), sums["empty"] == 0]
    for x in (p, q):
        checks.extend([(x == 0.9375).all(), (state[x]["exp_avg"] == 0.5).all(), (state[x]["exp_avg_sq"] == 1).all()])
    return bool(torch.stack(checks).all())


@cache
def _verified(library, check):
    # Only scratch tensors are visible during setup. Cache failures as well as successes.
    try:
        with torch.inference_mode(False), torch.enable_grad():
            if check(torch.device("cuda", library.device)):
                return True
        logger.warning("CUDA parity failed for %s", check.__name__)
    except Exception as exc:
        logger.warning("CUDA startup probe %s failed: %s", check.__name__, exc)
    return False


def warm_training(unit, check, rank_min, **extra_checks):
    """COLLECTIVE. Admit each module only if it passes on every rank before graph capture."""
    checks = {unit: check, _UNIT: _check_adam, **extra_checks}
    libraries = {}
    activate({})
    try:
        loaded = warm(torch.device("cuda"), *checks, prepare={_UNIT: descriptor_writer})
        activate(loaded)
        for name, probe in checks.items():
            if name in loaded and _verified(loaded[name], probe):
                libraries[name] = loaded[name]
    finally:
        activate({})
    votes = rank_min([int(name in libraries) for name in checks])
    for name, enabled in zip(checks, votes, strict=True):
        if not enabled:
            libraries.pop(name, None)
            logger.warning("Using the original kernels for %s on every rank", name)
    activate(libraries)
    logger.info("Verified CUDA modules active on all ranks: %s", tuple(libraries))
    return bool(libraries)
