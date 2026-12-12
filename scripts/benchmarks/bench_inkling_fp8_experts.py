"""Time the two frozen Mini expert projections and their input gradients on a Hopper GPU."""

import argparse
import json
import math
import statistics
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from halo.hardware import DeviceCapabilities
from halo.kernels import inkling_mini
from halo.kernels.halo_fp8_frozen_moe import _input_grad, _project, pack_weight, quantize_gate_grad, quantize_rows
from halo.kernels.inkling_fp8_dx import prefetch_backward, scratch_leases, transpose_into
from halo.kernels.inkling_scaled_grouped import scaled_grouped_mm


def compare(bf16, fp8, bank=None, names=("bf16", "fp8")):
    # Capture each individual projection so the events include packing activations and
    # scaling, with the same launch mechanism as the training trunk. Exclude initialization.
    graphs = []
    outputs = []
    for i, call in enumerate((bf16, fp8)):
        slot = bank.scratch if i == 1 and bank is not None else None
        outputs.append(call())
        graph = torch.cuda.CUDAGraph()
        with slot.lease() if slot else nullcontext():
            with torch.cuda.graph(graph), slot.schedule([bank.weight_dx]) if slot else nullcontext():
                output = call()
            graph.replay()
        torch.testing.assert_close(output, outputs[-1], rtol=0, atol=0)
        graphs.append((graph, output))
    torch.cuda.synchronize()
    ref, candidate = (output.float() for graph, output in graphs)
    relative_l2 = (candidate - ref).norm().item() / ref.norm().item()
    if not math.isfinite(relative_l2) or relative_l2 > 0.04:
        raise ValueError(f"Projection {names[1]} differed from {names[0]}: relative L2 = {relative_l2}")
    times = [[], []]
    for rep in range(12):
        for i in (0, 1) if rep % 2 == 0 else (1, 0):
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(5):
                graphs[i][0].replay()
            stop.record()
            stop.synchronize()
            times[i].append(start.elapsed_time(stop) / 5)
    base, full = map(statistics.median, times)
    return {
        f"{names[0]}_ms": times[0],
        f"{names[1]}_ms": times[1],
        f"{names[0]}_median_ms": base,
        f"{names[1]}_median_ms": full,
        "speedup": base / full,
        "relative_l2": relative_l2,
    }


def time_transpose(weight, scratch):
    transpose_into(weight, scratch.codes)
    times = []
    for _ in range(12):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        transpose_into(weight, scratch.codes)
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    median = statistics.median(times)
    return {"ms": times, "median_ms": median, "read_write_GB_s": 2 * weight.nbytes / (1e6 * median)}


def check_prefetch_replays():
    # Alternate distinct banks on each slot, including a tied visit. Rewrite
    # the cotangents between replays to detect stale output or scratch reads.
    ends = torch.tensor([0, 21, 21, 64], device="cuda", dtype=torch.int32)
    visits = (2, 1, 2, 1, 0)
    plans, calls = {}, []
    banks = []
    for hidden in (64, 128):
        scratch = None
        by_layer = []
        for _ in range(3):
            w = torch.randn(4, hidden, 128, device="cuda", dtype=torch.bfloat16)
            bank = pack_weight(w, shared=True, scratch=scratch)
            scratch = bank.scratch
            by_layer.append(bank)
        banks.append(by_layer)
        plans[scratch] = [by_layer[i].weight_dx for i in visits]
    dy = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    for layer in visits:
        calls.extend(projection[layer] for projection in banks)

    def gradients():
        return [_input_grad(dy, b.weight_dx, b.scale, ends, b.scratch) for b in calls]

    gradients()
    graph = torch.cuda.CUDAGraph()
    with scratch_leases(plans):
        with torch.cuda.graph(graph), prefetch_backward(plans):
            outputs = gradients()
        graph.replay()
    for _ in range(3):
        dy.normal_()
        eager = gradients()
        with scratch_leases(plans):
            graph.replay()
        for expected, actual in zip(eager, outputs, strict=True):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    return {"distinct_layers": 3, "visits": list(visits), "projections": 2, "checked_replays": 3}


def main(dest, sizes):
    if not DeviceCapabilities.probe().supports_sm90_wgmma:
        raise RuntimeError("Frozen expert comparisons require Hopper")
    torch.manual_seed(123)
    report = {
        "seed": 123,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "prefetch": check_prefetch_replays(),
        "cases": [],
    }
    for name, k, n in (("gate_up", 2304, 2304), ("down", 1152, 2304)):
        w = torch.randn(128, k, n, dtype=torch.bfloat16, device="cuda").mul_(k**-0.5)
        bank = pack_weight(w, shared=True)
        transpose = time_transpose(bank.weight_dx, bank.scratch)
        for tokens in sizes:
            # Generate top-eight routes without replacement for every token.
            routes = torch.rand(tokens, 128, device="cuda").topk(8, dim=-1).indices
            ends = routes.flatten().bincount(minlength=128).cumsum(0, dtype=torch.int32)
            x = torch.randn(tokens * 8, k, dtype=torch.bfloat16, device="cuda")
            dy = torch.randn(tokens * 8, n, dtype=torch.bfloat16, device="cuda")
            forward = compare(
                lambda x=x, w=w, ends=ends: F.grouped_mm(x, w, offs=ends),
                lambda x=x, bank=bank, ends=ends: _project(x, bank.weight, bank.scale, ends),
            )
            backward = compare(
                lambda dy=dy, w=w, ends=ends: F.grouped_mm(dy, w.mT, offs=ends),
                lambda dy=dy, bank=bank, ends=ends: _input_grad(dy, bank.weight_dx, bank.scale_dx, ends, bank.scratch),
                bank,
            )
            q, scale = quantize_rows(dy, channels=bank.scale, ends=ends)
            gemm = compare(
                lambda dy=dy, w=w, ends=ends: F.grouped_mm(dy, w.mT, offs=ends),
                lambda bank=bank, q=q, scale=scale, ends=ends: bank.scratch._mm(q, scale, ends),
            )
            report["cases"].append(
                {
                    "projection": name,
                    "tokens": tokens,
                    "routed_rows": len(x),
                    "forward": forward,
                    "input_gradient": backward,
                    "transpose": transpose,
                    "input_gradient_prequantized_pretransposed": gemm,
                }
            )
            dest.write_text(json.dumps(report, indent=2, allow_nan=False))
        del bank, w


def route_cases(paths, sizes):
    """Use actual unsorted top-eight IDs when supplied, so timing includes the observed imbalance."""
    if not paths:
        for tokens in sizes:
            yield "random", torch.rand(tokens, 128, device="cuda").topk(8, dim=-1).indices
        return
    for path in paths:
        routes = torch.load(path, weights_only=True, map_location="cpu")
        if (
            not isinstance(routes, torch.Tensor)
            or routes.ndim != 2
            or routes.shape[-1] != 8
            or routes.dtype not in (torch.int32, torch.int64)
            or not routes.numel()
            or routes.min() < 0
            or routes.max() >= 128
        ):
            raise ValueError(f"Expected a nonempty integer [tokens,8] tensor of local expert IDs in {path}")
        yield str(path), routes.to("cuda", dtype=torch.long)


def backend_comparison(args):
    if not DeviceCapabilities.probe().supports_sm90_wgmma:
        raise RuntimeError("Frozen expert comparisons require SM90")
    torch.manual_seed(123)
    opts = inkling_mini.MiniKernelOptions(hopper_sft=True)
    inkling_mini.options = opts
    report = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "seed": 123,
        "backend": args.backend,
        "quant_warps": opts.w13_quant_warps,
        "cases": [],
    }
    # Both orientations remain fixed across replays. No transpose cost is charged to either backend.
    for gate in (True, False):
        k, n = (2304, 2304) if gate else (1152, 2304)
        w = torch.randn((128, k, n), device="cuda", dtype=torch.bfloat16).mul_(k**-0.5)
        bank = pack_weight(w, shared=True)
        del w
        transpose_into(bank.weight_dx, bank.scratch.codes)
        for source, routes in route_cases(args.routes, args.tokens):
            rows = routes.numel()
            ids, order = routes.flatten().sort(stable=True)
            ends = ids.bincount(minlength=128).cumsum(0, dtype=torch.int32)
            token_idx = order // 8
            tokens = torch.randn((len(routes), k), device="cuda", dtype=torch.bfloat16)
            caps = (8.0, 8.0)
            pre = torch.randn((rows, 2304), device="cuda", dtype=torch.bfloat16)
            dh = torch.randn((rows, 1152 if gate else n), device="cuda", dtype=torch.bfloat16)

            def forward(
                candidate, gate=gate, tokens=tokens, token_idx=token_idx, bank=bank, ends=ends, pre=pre, caps=caps
            ):
                opts.w13_grouped = args.backend if candidate else "native"
                opts.w13_quant_warps = report["quant_warps"] if candidate else 4
                if gate:
                    x = tokens if candidate else tokens.index_select(0, token_idx)
                    return _project(x, bank.weight, bank.scale, ends, token_idx=token_idx if candidate else None)
                return _project(pre, bank.weight, bank.scale, ends, caps)

            def backward(candidate, ids=ids, gate=gate, pre=pre, dh=dh, caps=caps, bank=bank, ends=ends):
                opts.w13_grouped = args.backend if candidate else "native"
                opts.w13_quant_warps = report["quant_warps"] if candidate else 4
                row_ids = ids if candidate else None
                if gate:
                    q, scale = quantize_gate_grad(pre, dh, caps, bank.scale, ends, row_ids)
                else:
                    q, scale = quantize_rows(dh, channels=bank.scale, ends=ends, row_expert=row_ids)
                return scaled_grouped_mm(q, bank.scratch.codes.mT, scale, bank.scratch.ones, ends)

            result = {
                "projection": "gate/up" if gate else "down",
                "tokens": len(routes),
                "source": source,
                "counts": ids.bincount(minlength=128).tolist(),
            }
            for name, fn in (("forward", forward), ("dx", backward)):
                result[name] = compare(lambda fn=fn: fn(False), lambda fn=fn: fn(True), names=("wave12", "wave13"))
            report["cases"].append(result)
            args.dest.write_text(json.dumps(report, indent=2, allow_nan=False))
        del bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--backend",
        choices=("native", "triton"),
        help="Compare all four Wave-13 projection paths against native Wave-12 FP8",
    )
    parser.add_argument(
        "--routes",
        action="append",
        type=Path,
        help="Top-eight expert ID tensor saved from a training visit. Repeat for additional visits.",
    )
    parser.add_argument("--tokens", nargs="+", type=int, default=[1024], help="Row counts for random routes")
    args = parser.parse_args()
    if any(size < 1 for size in args.tokens):
        parser.error("--tokens requires positive row counts")
    if args.backend:
        backend_comparison(args)
    elif args.routes:
        parser.error("--routes requires --backend")
    else:
        main(args.dest, args.tokens)
