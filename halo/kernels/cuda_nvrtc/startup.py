"""Check local CUDA arithmetic on disposable tensors before publishing either module."""

import logging
from functools import cache

import torch

from halo.env import cuda_nvrtc_enabled
from halo.kernels.cuda_nvrtc import adamw, experts, runtime
from halo.runtime.device_caps import BF16_TARGETS

logger = logging.getLogger(__name__)


def _check(result, expected):
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


def _verify_experts(device):
    # Missing slots, two valid experts and one empty expert. No random draws during warmup.
    ids = torch.tensor([[2, 0], [0, -1], [2, 0]], device="cpu")
    x = torch.arange(48, device="cpu").reshape(3, 16).bfloat16()
    weights = torch.full(ids.shape, 0.5, dtype=torch.float32, device=device)
    y, idx, gates, groups, ends, inv, dest = experts.permute(x.to(device), ids.to(device), weights, 3, (3, 0, 2))
    tokens = torch.tensor([0, 1, 2, 0, 2], device="cpu")
    _check(idx, tokens)
    _check(groups, torch.tensor([0, 0, 0, 2, 2], device="cpu"))
    _check(ends, torch.tensor([3, 3, 5], dtype=torch.int32, device="cpu"))
    _check(inv, torch.tensor([[0, 3], [1, 5], [2, 4]], device="cpu"))
    _check(dest, torch.tensor([3, 0, 1, 5, 4, 2], dtype=torch.int32, device="cpu"))
    _check(y, x[tokens])
    _check(gates, torch.full_like(gates, 0.5, device="cpu"))
    expected = x.clone()
    expected[1] *= 0.5
    _check(experts.combine(y, inv, gates), expected)
    dx, dw = experts.scatter(torch.ones_like(y[:3]), y, gates, idx)
    _check(dx, torch.full_like(dx, 0.5, device="cpu"))
    _check(dw, x[tokens].float().sum(1).to(gates.dtype))

    # Verify missing slot zeros, bias addition and the bias-gradient mask.
    slots = torch.tensor([1, 2, 5, 0, 4], device=device)
    mask = y.new_empty((3, 5))
    bias = y.new_ones((3, 16))
    dx, dw = experts.scatter(
        torch.ones_like(y[:3]), y, gates, slots, packed_k=2, bias=bias, groups=groups, mask=mask
    )
    _check(mask, torch.tensor([[1, 1, 1, 0, 0], [0] * 5, [0, 0, 0, 1, 1]], device="cpu", dtype=y.dtype))
    _check(dx, torch.full_like(dx, 0.5, device="cpu"))
    expected = (x.float().sum(1) + 16).bfloat16().float()[:, None].repeat(1, 2)
    expected[1, 1] = 0
    _check(dw, expected)

    a = (x[0:1] % 7 - 3).float()
    out = torch.empty_like(y[:1])
    gate = a.to(device=device, dtype=out.dtype)
    up = torch.ones_like(gate)
    if not experts.glu(gate, up, out, clamp=(1.702, 2.0)):
        raise RuntimeError("SwiGLU declined the startup check")
    limited = a.clamp(max=2)
    _check(out, (limited * (1.702 * limited).sigmoid() * 2).bfloat16())


def _verify_adam(device, module):
    # Binary fractions give exact answers even with stochastic BF16 rounding.
    p = torch.ones(1027, dtype=torch.float32, device=device)
    q = torch.ones(7, dtype=torch.bfloat16, device=device)
    updates = [
        adamw.AdamTensor(t, torch.full_like(t, g), torch.zeros_like(t), torch.zeros_like(t), seed=7)
        for t, g in ((p, 2), (q, -2))
    ]
    norm_sq = adamw.bucket_norm_sq([u.grad for u in updates])
    _check(norm_sq, torch.tensor(4136.0, dtype=torch.float32, device="cpu"))
    hparams = adamw._coefficients(1, 0.125, (0.5, 0.75), 1e-8, 0.25)
    for skip in (False, True):
        if not adamw.step_with_scale_(module, updates, hparams, None, torch.tensor(skip, device=device), 1):
            raise RuntimeError("AdamW declined the startup check")
        for u, sign in zip(updates, (1, -1), strict=True):
            _check(u.param, torch.full_like(u.param, 0.96875 - sign * 0.125, device="cpu"))
            _check(u.exp_avg, torch.full_like(u.param, sign, device="cpu"))
            _check(u.exp_avg_sq, torch.ones_like(u.param, device="cpu"))


@torch.no_grad()
def verify(name, device, module):
    if name == "experts":
        _verify_experts(device)
    else:
        _verify_adam(device, module)


@cache
def _warm(device):
    if torch.cuda.get_device_capability(device) not in BF16_TARGETS:
        return
    for name, entries, cooperative in (
        ("experts", ("route", "combine", "scatter_grad", "glu"), "route"),
        ("adamw", ("clip_adamw",), "clip_adamw"),
    ):
        try:
            module = runtime.load_module(name, device)
            if module is None:
                continue
            for entry in entries:
                module.function(entry)
            if not module.capacity(cooperative, 256):
                raise RuntimeError("Cooperative launch unavailable")
            runtime.check_and_publish(name, device, module, verify)
        except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError, AssertionError) as exc:
            logger.warning("Keeping native operations for %s on %s (%s)", name, device, exc)


def warm_experts(device):
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_available() and cuda_nvrtc_enabled():
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        _warm(device)
