"""Check the Mini operators on a single BF16 device.
python scripts/benchmarks/bench_inkling_kernels.py --iterations 5

Use --halo-root to select a patched Halo checkout. By default, the benchmark
compares operators and checkpointed small loops without loading weights.
Times include host submission and device completion. Compilation is excluded.
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import checkpoint

from halo.hardware import DeviceCapabilities
from halo.models.families.inkling2_messages import message_stack, with_message_cache
from halo.optimizers import adamw_bf16 as adam
from halo.optimizers.adamw_bf16 import multi_tensor_adamw


def load_kernels():
    from halo.kernels import (  # noqa: PLC0415 - configure the target before importing kernels
        inkling_triton_kernels_v5 as kernels,
    )

    return kernels


BITWISE = False
PROFILE_LAUNCHES = False


def check(label, got, ref, atol, *, report=True):
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise AssertionError(f"{label}: incompatible shape or dtype")
    error = (got.detach().float() - ref.detach().float()).abs().max().item()
    exact = torch.equal(got.detach().contiguous().view(torch.uint8), ref.detach().contiguous().view(torch.uint8))
    if report:
        print(json.dumps({"check": label, "max_abs": error, "exact": exact}), flush=True)
    if BITWISE and not exact:
        raise AssertionError(f"{label}: bitwise comparison failed, max abs {error}")
    torch.testing.assert_close(got, ref, rtol=0, atol=atol, msg=lambda err: f"{label}: {err}")


def elapsed(fn, iterations):
    fn()
    samples = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start))
    return statistics.median(samples)


def compare_time(label, baseline, candidate, iterations):
    base, new = (elapsed(fn, iterations) for fn in (baseline, candidate))
    print(json.dumps({"case": label, "reference_ms": base, "candidate_ms": new, "ratio": base / new}), flush=True)


def verify_launch_count(fn, *, graph, expected):
    """Count profiler events outside the timed iterations."""
    if not PROFILE_LAUNCHES:
        return

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        fn()
        torch.cuda.synchronize()
    events = trace.events()
    if graph:
        host = Counter(
            event.name.split("_v")[0] for event in events if event.device_type == torch.autograd.DeviceType.CPU
        )
        count = host.get("cudaGraphLaunch", 0) or host.get("cuGraphLaunch", 0)
        label = "host graph launches"
    else:
        count = sum(
            event.device_type == torch.autograd.DeviceType.CUDA and "_adam_bf16_sr_kernel" in event.name
            for event in events
        )
        label = "device AdamW update kernels"
    print(json.dumps({"profile": label, "observed": count, "expected": expected}), flush=True)
    if count != expected:
        raise AssertionError(f"CUPTI recorded {count} {label}, expected {expected}")


def paired(label, roles, baseline, candidate, atol, iterations):
    def run(fn, dy):
        y = fn(*roles)
        return (y, *torch.autograd.grad(y, roles, dy))

    dy = torch.randn_like(baseline(*roles)) / 16
    expected, actual = run(baseline, dy), run(candidate, dy)
    for i, (x, y) in enumerate(zip(actual, expected, strict=True)):
        check(f"{label}/{'forward' if i == 0 else 'grad' + str(i)}", x, y, atol)
    compare_time(label, lambda: run(baseline, dy), lambda: run(candidate, dy), iterations)


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def glu(x):
    gate, up = x.float().chunk(2, dim=-1)
    return (((gate / 4).tanh() * 4 * gate.sigmoid()) * ((up / 25).tanh() * 25)).to(x.dtype)


def bank_reference(block, partial):
    return rms(torch.cat((block, partial.unsqueeze(-2)), -2).float())


def operators(v, dtype, tokens, iterations):
    def tensor(*shape, scale=1.0):
        return (torch.randn(shape, device="cuda", dtype=dtype) * scale).requires_grad_()

    name = str(dtype)
    atol = 1e-3 if dtype == torch.bfloat16 else 1e-4
    roles = (
        tensor(tokens, 3072, scale=0.25),
        tensor(tokens, 2304),
        tensor(16, 2304, scale=2304**-0.5),
        tensor(3072, 16, scale=0.025),
    )
    paired(
        f"{name}/LoRA",
        roles,
        lambda base, x, a, b: base + F.linear(F.linear(x, a), b) * 2,
        lambda *args: v.LoraAB.apply(*args, 2.0),
        atol,
        iterations,
    )

    block, partial = tensor(1, tokens, 3, 2304)[:, :, 1:2].detach().requires_grad_(), tensor(1, tokens, 2304)

    class Norm(torch.nn.Module):
        def forward(self, x):
            return rms(x)

    @with_message_cache
    def read(block, partial):
        return message_stack(norm, block, partial, 0)

    norm = Norm()

    paired(f"{name}/residual-bank", (block, partial), bank_reference, read, atol, iterations)
    paired(
        f"{name}/SwiGLU",
        (tensor(8 * tokens, 2304),),
        glu,
        lambda x: v.ExpertSwiGLU.apply(x, 4.0, 25.0),
        atol,
        iterations,
    )


class FixtureLayer(torch.nn.Module):
    """Small deterministic decoder stand-in for graph scheduling and gradient checks."""

    gradient_checkpointing = True

    def __init__(self, width, device, dtype):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(16, width, device=device, dtype=dtype) / width**0.5)

    def forward(self, x, message):
        low = F.linear(x + message, self.weight)
        return x + (low.tanh() @ self.weight) / 32


class LoopFixture(torch.nn.Module):
    def __init__(self, width, device, dtype):
        super().__init__()
        self.layers = torch.nn.ModuleList([FixtureLayer(width, device, dtype) for _ in range(24)])

    def forward(self, x):
        def visit(i, h, msg):
            return checkpoint(self.layers[i], h, msg, use_reentrant=True, preserve_rng_state=False)

        zero = torch.zeros_like(x)
        for i in range(6):
            x = visit(i, x, zero)
        start, msg = x, zero
        for _ in range(3):
            x = start
            for i in range(6, 18):
                x = visit(i, x, msg)
            msg = x / 8
        for i in range(18, 24):
            x = visit(i, x, zero)
        return x


def graphs(v, dtype, iterations):
    model = LoopFixture(64, "cuda", dtype)
    x = torch.randn(1, 17, 64, device="cuda", dtype=dtype, requires_grad=True)
    params = tuple(model.parameters())
    g = v.FullLoopGraph(model, x, params, model.layers)
    assert g.visit_counts == (48, 48)
    atol = 1e-3 if dtype == torch.bfloat16 else 1e-4

    def step(fn, a, dy, initial):
        for p, old in zip(params, initial, strict=True):
            p.grad = None if old is None else old.clone()
        a.grad = None
        y = fn(a)
        y.backward(dy)
        return [y.detach(), a.grad, *(p.grad for p in params)]

    for iteration in range(3):
        a = torch.randn_like(x).requires_grad_()
        dy = torch.randn_like(x) / 16
        initial = [None if iteration != 1 else torch.ones_like(p) / 8 for p in params]
        expected = step(model, a, dy, initial)
        actual = step(g, a, dy, initial)
        for i, (u, w) in enumerate(zip(actual, expected, strict=True)):
            check(f"replay {iteration} role {i}", u, w, atol, report=False)
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-0.02)
    assert (g.replays, g.bypasses) == (2, 1), "expected two fresh-gradient replays and one eager accumulation"
    initial = [None] * len(params)
    compare_time(
        f"{dtype}/48+48-small-loop", lambda: step(model, a, dy, initial), lambda: step(g, a, dy, initial), iterations
    )
    verify_launch_count(lambda: step(g, a, dy, initial), graph=True, expected=2)
    print(json.dumps({"graph_replays": g.replays, "captured_visits": g.visit_counts, "changed_input_steps": 3}))


def adamw(v, iterations):
    group = {"lr": 1e-4, "betas": (0.9, 0.999), "weight_decay": 0.01, "eps": 1e-8}
    shapes = [
        (16, k) if side == 0 else (n, 16)
        for _ in range(24)
        for k, n in ((2304, 3072), (2304, 1024), (2304, 1024), (2304, 384), (3072, 2304))
        for side in range(2)
    ]

    def states():
        return [
            (
                torch.nn.Parameter(torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.1),
                torch.randn(s, device="cuda", dtype=torch.bfloat16) * 0.02,
            )
            for s in shapes
        ]

    original = states()

    def replica():
        result = []
        for p, grad in original:
            w = torch.nn.Parameter(p.detach().clone())
            w.grad = grad
            result.append((w, {"exp_avg": torch.zeros_like(w), "exp_avg_sq": torch.zeros_like(w)}))
        return result

    left, right = replica(), replica()

    def update(state, step):
        return [adam._fused_update(p, str(i), {**s, "step": step}, group) for i, (p, s) in enumerate(state)]

    @torch.no_grad()
    def single(updates, scale, skip):
        for u in updates:
            index, hp, n = adam._launch_tables([u])
            adam._launch_fused(
                [u],
                index.pin_memory().to("cuda", non_blocking=True),
                hp.pin_memory().to("cuda", non_blocking=True),
                n,
                scale,
                skip,
                1,
            )

    for i in range(1, 4):
        left_updates, r = update(left, i), update(right, i)
        assert len(r) == 240 and len({u.group_key for u in r}) == 1
        scale = torch.tensor(0.8, device="cuda")
        skip = torch.tensor(i == 2, device="cuda")
        single(left_updates, scale, skip)
        multi_tensor_adamw(r, scale, skip)
        for idx, ((p, s), (q, t)) in enumerate(zip(left, right, strict=True)):
            for role, a, b in (
                ("weight", p, q),
                ("moment1", s["exp_avg"], t["exp_avg"]),
                ("moment2", s["exp_avg_sq"], t["exp_avg_sq"]),
            ):
                if not v._same_bits(a.detach(), b.detach()):
                    raise AssertionError(f"Adam step {i} tensor {idx}/{role} differs at the bit level")
    print(json.dumps({"adam_tensor_count": 240, "updates_per_candidate_launch": 240, "bitwise_steps": 3}), flush=True)
    compare_time(
        "AdamW-SR 240 individual vs one grouped update",
        lambda: single(left_updates, scale, None),
        lambda: multi_tensor_adamw(r, scale, None),
        iterations,
    )
    verify_launch_count(lambda: single(left_updates, scale, None), graph=False, expected=240)
    verify_launch_count(lambda: multi_tensor_adamw(r, scale, None), graph=False, expected=1)


def main():
    global BITWISE, PROFILE_LAUNCHES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--tokens", type=int, default=128, help="positive row count for the microbenchmark")
    parser.add_argument("--halo-root", type=Path, help="repository with parity-clean Wave 5 applied")
    parser.add_argument("--bitwise", action="store_true", help="require every operator and gradient bit to match")
    parser.add_argument(
        "--profile-launches", action="store_true", help="verify host graph launches and Adam kernel counts with CUPTI"
    )
    args = parser.parse_args()
    PROFILE_LAUNCHES = args.profile_launches
    BITWISE = args.bitwise
    if args.iterations < 1 or args.tokens < 1:
        parser.error("tokens and iterations must be positive")
    if os.getenv("CUDA_VISIBLE_DEVICES") == "" or not torch.cuda.is_available():
        parser.exit(2, "The benchmark needs one visible CUDA device.\n")
    if torch.cuda.device_count() != 1 or not DeviceCapabilities.probe().supports_portable_bf16:
        parser.error("select one BF16-capable device with CUDA_VISIBLE_DEVICES")
    if args.halo_root:
        sys.path.insert(0, str(args.halo_root.resolve()))
    elif Path(__file__).parent.name == "benchmarks":
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    v = load_kernels()
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "triton": triton.__version__,
                "seed": 42,
                "tokens": args.tokens,
                "iterations": args.iterations,
            }
        )
    )
    for dtype in (torch.float32, torch.bfloat16):
        operators(v, dtype, args.tokens, args.iterations)
        graphs(v, dtype, args.iterations)
    adamw(v, args.iterations)
    print("PASS: operator, AdamW and synthetic full-loop replay checks")


if __name__ == "__main__":
    main()
