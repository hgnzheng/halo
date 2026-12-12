"""Check the compiled routing and AdamW kernels before model loading."""

import logging
from types import SimpleNamespace

import torch

from halo.kernels.cuda_nvrtc import adam, routing
from halo.kernels.cuda_nvrtc.runtime import activate, warm

logger = logging.getLogger(__name__)


def _check(actual, expected):
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def _verify_routing(device):
    # Cross a histogram block boundary, with missing slots, ties and empty experts.
    ids = torch.tensor([[3, -1, 0, 2], [-1, -1, 3, 0], [0, 2, 2, 3]], device="cpu").repeat(23, 1)
    flat = ids.flatten()
    live = torch.where(flat >= 0)[0]
    slots = live[flat[live].argsort(stable=True)]
    experts, tokens = flat[slots], slots // ids.size(1)
    dest = torch.full_like(flat, len(slots))
    dest[slots] = torch.arange(len(slots), device="cpu")
    inv = dest.view_as(ids).sort(dim=1).values
    ends = experts.bincount(minlength=32).cumsum(0)
    maps = routing.sort_slots(ids.to(device), len(ends), len(slots), None)
    # Check indices before letting any kernel dereference them.
    expected = tokens, experts, ends.int(), inv, slots.int(), dest.int()
    for actual, ref in zip(maps, expected, strict=True):
        _check(actual, ref)

    selected = (flat + 1).mul(63).to(device)
    counts = (flat + 1).mul(63).bincount(minlength=256).float()
    counter = routing.expert_load(selected, 256, None)
    _check(counter, counts)
    _check(routing.expert_load(selected, 256, counter), counts * 2)

    x = (torch.arange(len(ids) * 16, device="cpu").view(-1, 16) % 13 - 6).bfloat16()
    weights = (torch.arange(len(flat), device="cpu") % 7 + 1).float() / 8
    packed, routed = routing.gather_tokens(x.to(device), maps[0], weights.to(device), maps[4])
    _check(packed, x[tokens])
    _check(routed, weights[slots].bfloat16())
    scale = (weights.view_as(ids) * (ids >= 0)).sum(1, keepdim=True)
    _check(routing.combine(packed, maps[3], routed), (x.float() * scale).bfloat16())
    _check(routing.combine(packed, maps[3], None), x * (ids >= 0).sum(1, keepdim=True))
    dx, dw = routing.combine_grad(x.to(device), packed, routed, maps[0], True)
    _check(dx, (x[tokens].float() * weights[slots, None]).bfloat16())
    _check(dw, x[tokens].float().square().sum(1))


def _verify_adam(device):
    # All updates are exactly representable, independent of stochastic rounding.
    p = torch.ones(1027, dtype=torch.float32, device=device)
    q = torch.ones(7, dtype=torch.bfloat16, device=device)
    p.grad, q.grad = torch.full_like(p, 2), torch.full_like(q, -2)
    norms = adam.bucket_norms({"expert": [p.grad], "empty": [], "other": [q.grad]})
    _check(torch.stack(list(norms.values())), torch.tensor([4108.0, 0.0, 28.0], dtype=torch.float32, device="cpu"))
    groups = [{"params": [p, q], "param_names": ["p", "q"], "betas": (0.5, 0.75)}]
    state = {x: {"step": 0, "exp_avg": torch.zeros_like(x), "exp_avg_sq": torch.zeros_like(x)} for x in (p, q)}
    opt = SimpleNamespace(param_groups=groups, state=state, _cuda_hashes={"p": 5, "q": 7})
    scale = (torch.tensor(128.0, device=device, dtype=torch.float32), 64.0)

    def factors(group, step):
        return (*group["betas"], 0.5, 0.5, 0.0, 0.875)

    for skip in (False, True):
        if not adam.try_step(opt, factors, 1, scale, torch.tensor(skip, device=device), {id(p)}, 2):
            raise RuntimeError("CUDA AdamW declined the probe")
        # Clipping halves both gradients. Expert division halves the first again.
        for x, grad, weight in ((p, 0.5, 0.625), (q, -1.0, 1.125)):
            for t, value in ((x, weight), (state[x]["exp_avg"], grad / 2), (state[x]["exp_avg_sq"], grad**2 / 4)):
                _check(t, torch.full_like(t, value, device="cpu"))


def _probe(unit, verify):
    device = torch.device("cuda")
    try:
        libraries = warm(device, unit)
        if unit in libraries:
            activate(libraries)
            verify(device)
            return libraries[unit]
    except Exception as exc:  # Every rank must still vote if its driver or host compiler fails.
        logger.warning("CUDA startup check failed for %s: %s", unit, exc)
    finally:
        activate({})
    return None


@torch.no_grad()
def warm_training(rank_min):
    """COLLECTIVE. Enable a kernel group only after every rank passes its numerical check."""
    selected = {}
    for unit, verify in ((routing.UNIT, _verify_routing), (adam.UNIT, _verify_adam)):
        candidate = _probe(unit, verify)
        if rank_min([int(candidate is not None)])[0]:
            selected[unit] = candidate
            logger.info("CUDA startup check passed on all ranks for %s", unit)
        else:
            logger.warning("CUDA %s unavailable on at least one rank. Keeping the original kernels.", unit)
    activate(selected)
    return bool(selected)
