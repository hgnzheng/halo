"""Deterministic forward and backward checks on private storage before the first training step."""

import logging
from functools import cache

import torch

from halo.env import nemotron_nvrtc_mode
from halo.kernels.cuda_nvrtc.adamw import check_optimizer
from halo.kernels.cuda_nvrtc.moe import launch_scatter_grad
from halo.kernels.cuda_nvrtc.runtime import _warmed_modules, load_module
from halo.runtime.device_caps import BF16_TARGETS

logger = logging.getLogger(__name__)


def _check_moe_rows(module, ref, width):
    device = module.device
    x = torch.arange(11 * width, device=device).remainder(17).sub(8).bfloat16().view(11, width)
    dy, y, dx = torch.ones_like(x), torch.empty_like(x), torch.empty_like(x)
    module.launch("relu2", 11, 256, (x, dy, y, dx, 11, width, width, width))
    ok = (y == x.relu().square()).all() & (dx == 2 * x.relu()).all()
    if blocks := min(2, module.capacity("route", 256)):
        # Exercise up to two cooperative blocks and one missing slot per row.
        assignment = ref.clone()
        assignment[:, -1] = -1
        hist = ref.new_empty((2, 256), dtype=torch.int32)
        ends, inv, slots = hist.new_empty(129), hist.new_empty(ref.shape), hist.new_empty(55)
        rows, groups = ref.new_empty(55), ref.new_empty(55)
        ordered = x.new_empty((55, width))
        shape = (11, 6, 128, width, width, 55)
        module.launch(
            "route",
            blocks,
            256,
            (None, None, assignment, None, x, ordered, hist, ends, inv, slots, *shape, rows, groups),
            cooperative=True,
        )
        order = assignment.flatten().remainder(129).argsort(stable=True)[:55]
        ok &= (slots == order).all() & (rows == order // 6).all() & (groups == assignment.flatten()[order]).all()
        ok &= (ordered == x[order // 6]).all() & (ends[-2] == 55) & (ends[-1] == 1)
        gates = x.new_full((55,), 0.5)
        module.launch("combine", 11, 256, (ordered, gates, inv, y, 55, 11, 6, width, 0))
        de, dw = torch.empty_like(ordered), x.new_zeros(66, dtype=torch.float32)
        launch_scatter_grad(module, dy, ordered, gates, rows, slots, de, dw)
        ok &= (y == x * 2.5).all() & (de == 0.5).all() & (dw[order] == ordered.sum(1)).all()
    return ok


def check_moe(module):
    device = module.device
    scores = (
        torch.arange(11 * 128, device=device)
        .reshape(11, 128)
        .mul(37)
        .remainder(131)
        .float()
        .sub_(65)
        .div_(16)
        .sigmoid_()
    )
    scores[0].zero_()
    bias = torch.zeros(128, device=device, dtype=torch.float32)
    ids = scores.new_empty((11, 6), dtype=torch.long)
    selected = scores.new_empty(ids.shape)
    module.launch("select_top6", 2, 256, (scores, bias, ids, selected, 11))
    cutoff = scores.topk(6).values[:, -1:]
    e = torch.arange(128, device=device)
    ref = torch.where(scores > cutoff, e, torch.where(scores == cutoff, e + 128, 256)).argsort()[:, :6]
    ok = (ids == ref).all() & (selected == scores.gather(1, ref)).all()
    # Check a second vector per thread, then a scalar tail and misaligned row starts.
    for width in (256 * 8 + 8, 19):
        ok &= _check_moe_rows(module, ref, width)
    return bool(ok)


def check_mamba(module):
    # A constant signal makes the causal edge, time-step gradient and normalization analytic.
    x = torch.ones((2, 512), device=module.device, dtype=torch.float32)
    gate, w = x.bfloat16(), x[0]
    y, dx, dg, part = torch.empty_like(gate), torch.empty_like(x), torch.empty_like(gate), torch.empty_like(w)
    shape = (2, 512, 512, 1, 1.0e-5)
    module.launch("gated_rms", 2, 256, (x, gate, w, y, *shape))
    module.launch("norm_grad", 1, 256, (x, gate, w, gate, dx, dg, part, *shape))
    ok = (y == 1).all() & (dx.abs() < 1.0e-4).all() & (dg.abs() < 1.0e-4).all() & ((part - 2).abs() < 1.0e-4).all()
    p = gate.new_zeros((2, 10304))
    p[:, 4096:10240] = 1
    taps, bias, dt = gate.new_ones((6144, 4)), gate.new_zeros(6144), x.new_zeros(64)
    planes = tuple(gate.new_empty((2, width)) for width in (4096, 1024, 1024))
    step = x.new_empty((2, 64))
    module.launch("conv", 50, 256, (p, taps, bias, dt, None, *planes, step, 2, 1, 0.0, 10.0))
    dp, sums = torch.empty_like(p), x.new_empty(30784)
    module.launch(
        "conv_grad",
        49,
        128,
        (
            p,
            taps,
            bias,
            dt,
            None,
            *(torch.ones_like(plane) for plane in planes),
            gate.new_ones((2, 4096)),
            torch.ones_like(step),
            dp,
            sums,
            2,
            1,
            1,
            0.0,
            10.0,
        ),
    )
    ref = torch.arange(1, 3, device=x.device).float()[:, None]
    s = ref.sigmoid()
    grad = s * (1 + ref * (1 - s))
    ok &= (torch.cat(planes, dim=1) == (ref * s).bfloat16()).all() & (step == 0.69140625).all()
    ok &= (dp[:, :4096] == 1).all() & (dp[:, 10240:] == 0.5).all()
    ok &= (dp[:, 4096:10240] == grad.flip(0).cumsum(0).flip(0).bfloat16()).all()
    ok &= ((sums[24576:30720] - grad.sum()).abs() < 1.0e-5).all() & (sums[30720:] == 1).all()
    return bool(ok)


@cache
def _checked(device):
    """Never expose a partially loaded or unchecked module to a training stream."""
    modules = {}
    for name, symbols, probe in (
        ("moe", ("select_top6", "relu2", "combine", "scatter_grad", "route"), check_moe),
        ("adamw", ("clip_adamw",), check_optimizer),
        ("mamba", ("conv", "conv_grad", "gated_rms", "norm_grad"), check_mamba),
    ):
        try:
            module = load_module(name, device)
            if module is None:
                continue
            for symbol in symbols:
                module.function(symbol)
            with torch.no_grad():
                if not probe(module):
                    raise ValueError("numerical disagreement")
            modules[name] = module
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as error:
            logger.warning("Skipping CUDA %s on %s (%s)", name, device, error)
    return modules


def warm_nemotron(device, agree):
    """Join the same readiness vote on every rank, including devices without NVRTC."""
    mode = nemotron_nvrtc_mode()
    if mode not in ("auto", "0", "1"):
        raise ValueError("HALO_CUDA_NVRTC (or HALO_NEMOTRON_NVRTC) expects 0, 1 or auto")
    local = {}
    if mode != "0" and torch.cuda.is_available() and torch.cuda.get_device_capability(device) in BF16_TARGETS:
        local = _checked(device)
    names = ("moe", "mamba", "adamw")
    for name, enabled in zip(names, agree([int(n in local) for n in names]), strict=True):
        if enabled:
            _warmed_modules[name, device] = local[name]
        else:
            _warmed_modules.pop((name, device), None)
        logger.info("Nemotron CUDA %s enabled=%s", name, bool(enabled))
