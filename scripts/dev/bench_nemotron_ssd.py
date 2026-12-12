"""Hopper numerical probe and SSD forward/backward profiler for the EP8 runner."""

import argparse
import json
from pathlib import Path

import torch

from halo.kernels.nemotron_ssd import tiled_chunk_scan
from halo.kernels.nemotron_ssd_legacy import tiled_chunk_scan as legacy
from halo.models.families.nemotron_h import _grouped_chunk_scan


def device_probe():
    from fla.modules.norm.layernorm_gated import rmsnorm_fn  # noqa: PLC0415 - hardware probe only

    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 8 or not all("H100" in d.name and d.total_memory >= 75 * 2**30 for d in devices):
        raise RuntimeError(f"Expected eight 80GB H100 GPUs, found {devices}")
    torch.manual_seed(73)
    torch.set_float32_matmul_precision("highest")

    def random(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).mul_(0.2)

    args = (
        random(1, 147, 64, 64),
        random(1, 147, 64),
        -torch.rand(64, device="cuda"),
        random(1, 147, 8, 128),
        random(1, 147, 8, 128),
        random(64),
        random(64),
    )
    args = tuple(t.requires_grad_() for t in args)
    x, dt, a, b, c, d, bias = args
    seq = (torch.arange(147, device="cuda") // 53).view(1, -1).int()
    for ids, spans in ((seq, ((0, 53), (53, 106), (106, 147))), (None, ((0, 147),))):
        pieces = []
        for lo, hi in spans:
            part, _ = _grouped_chunk_scan(
                x[:, lo:hi],
                dt[:, lo:hi],
                a,
                b[:, lo:hi],
                c[:, lo:hi],
                128,
                d,
                bias,
                None,
                True,
                (0, float("inf")),
            )
            pieces.append(part)
        oracle = torch.cat(pieces, 1)
        out = tiled_chunk_scan(*args, True, (0, float("inf")), ids)
        upstream = torch.randn_like(out)
        values = (out, *torch.autograd.grad(out, args, upstream))
        refs = (oracle, *torch.autograd.grad(oracle, args, upstream))
        for name, value, ref in zip(("y", "dx", "ddt", "da", "db", "dc", "dd", "dbias"), values, refs, strict=True):
            value, ref = value.float(), ref.float()
            err = (value - ref).abs()
            relative = err.norm() / ref.norm().clamp_min(1.0e-9)
            cosine = torch.nn.functional.cosine_similarity(value.flatten(), ref.flatten(), dim=0)
            print(
                f"packed={ids is not None} {name} relative_L2={relative.item():.6g} "
                f"max_abs={err.max().item():.6g} p95_abs={err.quantile(0.95).item():.6g} "
                f"cosine={cosine.item():.6g}",
                flush=True,
            )
            if not torch.isfinite(relative) or relative > 0.025 or cosine < 0.999:
                raise RuntimeError(f"SSD parity failed for {name}")
    x = x.detach().float().flatten(2).requires_grad_()
    z, w = random(*x.shape).requires_grad_(), random(x.shape[-1]).requires_grad_()
    fused = rmsnorm_fn(x, w, None, z=z, eps=1e-5, group_size=512, norm_before_gate=False)
    gated = (x * torch.nn.functional.silu(z.float())).unflatten(-1, (-1, 512))
    ref = (gated * (gated.square().mean(-1, keepdim=True) + 1e-5).rsqrt()).flatten(-2) * w
    dy = torch.randn_like(fused)
    torch.testing.assert_close(fused, ref, atol=0.0001, rtol=0.001)
    for got, expected in zip(
        torch.autograd.grad(fused, (x, z, w), dy),
        torch.autograd.grad(ref, (x, z, w), dy),
        strict=True,
    ):
        torch.testing.assert_close(got.float(), expected.float(), rtol=0.012, atol=0.01)


def profile(output):
    device_probe()
    dest = Path(output)
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(73)

    def rand(*shape):
        return (torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.15).requires_grad_()

    args = (
        rand(1, 1024, 64, 64),
        rand(1, 1024, 64),
        -torch.rand(64, device="cuda").requires_grad_(),
        rand(1, 1024, 8, 128),
        rand(1, 1024, 8, 128),
        rand(64),
        rand(64),
    )
    dy = torch.randn_like(args[0], dtype=torch.float32)

    def reference(x, dt, a, b, c, d, bias, softplus, limits, ids):
        return _grouped_chunk_scan(x, dt, a, b, c, 128, d, bias, None, softplus, limits)[0]

    summary = {}
    for name, fn in (("reference", reference), ("wave2", legacy), ("wave3", tiled_chunk_scan)):
        samples = []
        for index in range(5):
            start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
            torch.cuda.reset_peak_memory_stats()
            start.record()
            y = fn(*args, True, (0.0, float("inf")), None)
            mid.record()
            torch.autograd.grad(y, args, dy)
            end.record()
            end.synchronize()
            if index >= 2:
                samples.append(
                    {
                        "forward_ms": start.elapsed_time(mid),
                        "backward_ms": mid.elapsed_time(end),
                        "peak_bytes": torch.cuda.max_memory_allocated(),
                    }
                )
        summary[name] = samples
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        y = tiled_chunk_scan(*args, True, (0.0, float("inf")), None)
        torch.autograd.grad(y, args, dy)
    prof.export_chrome_trace(str(dest / "ssd.json"))
    (dest / "timings.json").write_text(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for the scan timings and trace on the data volume.")
    profile(parser.parse_args().output)


if __name__ == "__main__":
    main()
