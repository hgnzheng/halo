"""Launch options for FLA's autotuned Triton kernels, set before a loaded model's first launch: under
``HALO_FLA_L2NORM_FIXED_NB``, the q/k L2 norm on one compiled kernel and one tuned config per feature width and
dtype; on every run, the Hopper gated chunk backends where fla refuses its Triton kernel."""

import ast
import functools
import weakref

import torch
import torch.nn as nn
from fla.modules import l2norm as fla_l2norm
from fla.ops.utils import cache as fla_cache
from transformers import modeling_flash_attention_utils as hf_fa_utils
from triton.runtime.autotuner import Autotuner

from halo.env import env_flag
from halo.kernels.gated_delta_backward import register_torch_gated_backward

_L2NORM_KERNELS = ("l2norm_fwd_kernel", "l2norm_bwd_kernel")
_L2NORM_LAUNCH_NB = 1
# One FLA NB bucket of rows (``cdiv(rows, 2048 * 32)``): the single tuned config is picked at a size a packed run reaches.
_L2NORM_WARM_ROWS = 2048 * 32
_L2NORM_WARM_DTYPES = (torch.bfloat16, torch.float16)


def triton_autotuner(kernel) -> Autotuner | None:
    """The ``triton.Autotuner`` under ``kernel``'s ``triton.heuristics`` wrappers, or ``None``."""
    while kernel is not None and not isinstance(kernel, Autotuner):
        kernel = getattr(kernel, "fn", None)
    return kernel


class _ConstantNB:
    """The launcher FLA's autotuner calls in place of the JIT function, with ``NB`` held constant; every other attribute
    reads through to the function, so the autotuner's disk-cache key is unchanged."""

    def __init__(self, fn):
        self.fn = fn

    def run(self, *args, **kwargs):
        if "NB" in kwargs:
            kwargs["NB"] = _L2NORM_LAUNCH_NB
        return self.fn.run(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.fn, name)


def uses_fla_l2norm_fixed_nb() -> bool:
    return env_flag("HALO_FLA_L2NORM_FIXED_NB", True)


def _reads_nb(jit_function) -> bool:
    function = next(
        (node for node in ast.walk(ast.parse(jit_function.src)) if isinstance(node, ast.FunctionDef)), None
    )
    if function is None:
        raise RuntimeError(
            f"{jit_function.__name__} has no function definition in its source here, so whether it reads NB cannot be "
            "checked; set HALO_FLA_L2NORM_FIXED_NB=0 or update patch_fla_l2norm_nb for this fla release"
        )
    return any(
        isinstance(node, ast.Name) and node.id == "NB" for statement in function.body for node in ast.walk(statement)
    )


def patch_fla_l2norm_nb() -> None:
    """Idempotent, on every architecture. NB leaves the tuning key of FLA's ``l2norm_fwd_kernel`` and
    ``l2norm_bwd_kernel`` and their launches get a constant one: no kernel line reads NB, yet each new value compiles and
    tunes again mid-run. A pick can change the reduction order, not the value beyond fp32 rounding. Raises where a
    kernel is not an autotuned function keyed on NB, or reads NB."""
    for name in _L2NORM_KERNELS:
        tuner = triton_autotuner(getattr(fla_l2norm, name, None))
        if tuner is not None and isinstance(tuner.fn, _ConstantNB):
            continue
        if tuner is None or "NB" not in tuner.keys:
            raise RuntimeError(
                f"{fla_l2norm.__name__}.{name} is not an autotuned FLA kernel keyed on NB here; "
                "HALO_FLA_L2NORM_FIXED_NB needs updating for this fla release, or set it to 0"
            )
        if _reads_nb(tuner.fn):
            raise RuntimeError(
                f"{fla_l2norm.__name__}.{name} reads NB in its body in this fla release, so a constant NB would change "
                "it: set HALO_FLA_L2NORM_FIXED_NB=0"
            )
        tuner.keys = [key for key in tuner.keys if key != "NB"]
        tuner.cache = {}  # picks already made were keyed on NB
        tuner.fn = _ConstantNB(tuner.fn)


def _warm_l2norm_width(dim: int, device: torch.device) -> None:
    for dtype in _L2NORM_WARM_DTYPES:
        x = torch.full((_L2NORM_WARM_ROWS, dim), 0.5, device=device, dtype=dtype)
        y, rstd = fla_l2norm.l2norm_fwd(x)
        fla_l2norm.l2norm_bwd(y, rstd, x)


def warm_fla_l2norm(model: nn.Module) -> None:
    """Compile and tune the q/k L2 norm, forward and backward, at each key width and device of ``model``'s
    gated-delta-rule layers (the modules holding ``head_k_dim``), so no step does. Rank-local; a no-op with
    ``HALO_FLA_L2NORM_FIXED_NB=0``."""
    if not uses_fla_l2norm_fixed_nb():
        return
    layouts = set()
    for module in model.modules():
        width = getattr(module, "head_k_dim", None)
        parameter = next(module.parameters(), None)
        if width is not None and parameter is not None and parameter.device.type == "cuda":
            layouts.add((width, parameter.device))
    for width, device in sorted(layouts, key=str):
        _warm_l2norm_width(width, device)


def patch_flash_attn_packed_check() -> None:
    """Memoize transformers' ``_is_packed_sequence(position_ids, batch_size)`` per tensor identity and version.
    Stock transformers runs ``(arange - position_ids).abs().sum().bool()`` in every full-attention layer, forcing
    a host-blocking D2H stream sync per layer per forward/recompute pass even though every layer receives the same
    immutable ``position_ids`` tensor."""
    if not env_flag("HALO_OPT_CACHE_PACKED_SEQ_CHECK", True):
        return
    orig = getattr(hf_fa_utils, "_is_packed_sequence", None)
    if orig is None or getattr(orig, "_halo_cached", False):
        return
    cache: dict[tuple, tuple[weakref.ReferenceType, bool]] = {}

    @functools.wraps(orig)
    def cached_is_packed_sequence(position_ids, batch_size):
        if position_ids is None or batch_size != 1 or position_ids.shape[-1] == 1:
            return False
        if position_ids.is_inference():
            return orig(position_ids, batch_size)
        key = (
            id(position_ids),
            int(getattr(position_ids, "_version", 0)),
            int(position_ids.data_ptr()),
            int(batch_size),
            tuple(position_ids.shape),
        )
        hit = cache.get(key)
        if hit is not None and hit[0]() is position_ids:
            return hit[1]
        if len(cache) >= 64:
            cache.clear()
        result = bool(orig(position_ids, batch_size))
        cache[key] = (weakref.ref(position_ids), result)
        return result

    cached_is_packed_sequence._halo_cached = True
    hf_fa_utils._is_packed_sequence = cached_is_packed_sequence


def patch_fla_cached_autotuner_fastpath() -> None:
    """Short-circuit ``fla.ops.utils.cache.CachedAutotuner.run`` when ``FLA_CACHE_MODE`` is ``DISABLED``,
    avoiding hundreds of per-step ``AutotuneKey.build()`` dict/string allocations across GatedDeltaNet kernels."""
    if not env_flag("HALO_OPT_FLA_CACHE_FASTPATH", True):
        return
    cls = getattr(fla_cache, "CachedAutotuner", None)
    if cls is None or getattr(cls.run, "_halo_fastpath", False):
        return
    orig_run = cls.run

    @functools.wraps(orig_run)
    def fast_run(self, *args, **kwargs):
        if fla_cache.FLA_CACHE_MODE is fla_cache.FlaCacheMode.DISABLED:
            return Autotuner.run(self, *args, **kwargs)
        return orig_run(self, *args, **kwargs)

    fast_run._halo_fastpath = True
    cls.run = fast_run


def apply_fla_launch_options() -> None:
    """Idempotent; run before a loaded model's first FLA launch: the gated chunk backends fla selects where it
    refuses its Triton kernel, constant-NB q/k norm, packed-sequence sync cache, and the FLA autotuner fast path."""
    register_torch_gated_backward()
    if uses_fla_l2norm_fixed_nb():
        patch_fla_l2norm_nb()
    patch_flash_attn_packed_check()
    patch_fla_cached_autotuner_fastpath()
