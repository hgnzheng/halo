"""Capture one steady recording interval in a diagnostic launch, including the kit's logging costs.

Use the diagnostic launcher inside the Halo image. The worker imports the measured checkout.
No module hooks are registered: Qwen's graph eligibility depends on the absence of hooks.
"""

# Resolve the measured checkout only inside worker entry points.
# ruff: noqa: PLC0415

import functools
import gzip
import inspect
import json
import os
import sys
import time
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def ledger(trace):
    """Partition a step by actual GPU activity; attribute launches on their originating CPU thread.

    Simultaneous GPU phases have their own overlap bucket. In GPU gaps use the innermost
    labelled main-thread range. Preserve uncorrelated kernels and unexplained gaps explicitly.
    Chrome trace durations are microseconds.
    """
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    (step,) = [e for e in events if e["name"] == "qwen/STEP" and e.get("cat") == "user_annotation"]
    start, stop = step["ts"], step["ts"] + step["dur"]
    thread = (step["pid"], step["tid"])
    labels, launches = defaultdict(list), defaultdict(list)
    copy_ops = defaultdict(list)
    changes = defaultdict(list)
    changes[start], changes[stop] = [], []
    calls, inclusive = Counter(), Counter()
    api_ms, copies, comms = Counter(), Counter(), []

    def interval(e, kind, name):
        lo, hi = max(start, e["ts"]), min(stop, e["ts"] + e["dur"])
        if hi > lo:
            span = (kind, name, e["dur"])
            changes[lo].append((span, 1))
            changes[hi].append((span, -1))
            return hi - lo
        return 0

    for e in events:
        key = (e["pid"], e["tid"])
        name, cat = e["name"], e.get("cat")
        if cat == "cpu_op" and name in ("aten::_to_copy", "aten::copy_"):
            copy_ops[key].append(e)
        if (
            cat != "gpu_user_annotation"
            and name.startswith(("qwen/", "ep.", "FullyShardedDataParallel", "FSDP::", "Optimizer.step"))
            and name != "qwen/STEP"
        ):
            labels[key].append(e)
            if key == thread:
                interval(e, "host", name)
        if cat in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {}):
            launches[key].append(e)
            api_ms[name] += max(0, min(stop, e["ts"] + e["dur"]) - max(start, e["ts"])) / 1000
            if key == thread and any(word in name for word in ("Synchronize", "Memcpy", "Malloc")):
                interval(e, "host", name)

    correlations = {}
    for key, group in launches.items():
        ranges = iter(sorted(labels[key] + copy_ops[key], key=lambda e: e["ts"]))
        upcoming = next(ranges, None)
        stack = []
        for launch in sorted(group, key=lambda e: e["ts"]):
            t = launch["ts"]
            while upcoming is not None and upcoming["ts"] <= t:
                stack.append(upcoming)
                upcoming = next(ranges, None)
            stack = [e for e in stack if e["ts"] + e["dur"] >= t]
            scopes = [e for e in stack if e.get("cat") != "cpu_op" or e["name"].startswith("FSDP")]
            if scopes:
                label = min(scopes, key=lambda e: e["dur"])["name"]
                if any(e["name"] == "aten::_to_copy" for e in stack):
                    label += "/aten::_to_copy"
                correlations[launch["args"]["correlation"]] = label

    for e in events:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        # Keep the op name for unlabelled CUDA work, including NCCL and FSDP kernels.
        phase = correlations.get(e.get("args", {}).get("correlation"), "kernel/" + e["name"])
        dt = interval(e, "gpu", phase)
        if dt:
            calls[e["name"]] += 1
            args = e.get("args", {})
            if "Collective name" in args:
                comms.append(
                    {
                        k: args[k]
                        for k in (
                            "Collective name",
                            "dtype",
                            "In msg nelems",
                            "Out msg nelems",
                            "Group size",
                            "stream",
                        )
                        if k in args
                    }
                )
            if e.get("cat") == "gpu_memcpy":
                copies[e["name"]] += args.get("bytes", 0)
            inclusive[phase] += dt / 1000
    active, elapsed = Counter(), Counter()
    last = start
    for t in sorted(changes):
        dt = (t - last) / 1000
        if dt:
            gpu = sorted({name for kind, name, _ in active if kind == "gpu"})
            if gpu:
                bucket = " + ".join(gpu)
            else:
                host = [(dur, name) for kind, name, dur in active if kind == "host"]
                bucket = "GPU gap/" + (min(host)[1] if host else "unattributed")
            elapsed[bucket] += dt
        for span, delta in changes[t]:
            active[span] += delta
            if not active[span]:
                del active[span]
        last = t
    if not calls:
        raise ValueError("Step trace contains no GPU activity")
    return {
        "step_ms": (stop - start) / 1000,
        "exclusive_ms": dict(elapsed),
        "gpu_phase_ms": dict(inclusive),
        "kernel_calls": dict(calls),
        "cuda_api_ms": dict(api_ms),
        "memcpy_bytes": dict(copies),
        "collective_kernels": comms,
        "gpu_gap_ms": sum(v for k, v in elapsed.items() if k.startswith("GPU gap/")),
    }


def clock_mark(name, when):
    """Publish a same-host monotonic timestamp for the runner's process watchdog."""
    if os.environ.get("RANK") == "0":
        dest = Path(os.environ["QWEN_WINDOW_DIR"]) / name
        tmp = dest.with_suffix(".new")
        tmp.write_text(str(when))
        tmp.replace(dest)


def host_sample():
    """Per-thread on-CPU and runnable wait times in ns. Missing procfs is distinguishable from zero wait."""
    samples = {}
    for path in Path("/proc/self/task").glob("*/schedstat"):
        try:
            name = path.with_name("comm").read_text().strip()
            if int(path.parent.name) == os.getpid() or name.startswith("pt_autograd"):
                run, wait, switches = map(int, path.read_text().split())
                samples[path.parent.name] = [name, run, wait, switches]
        except (OSError, ValueError):
            continue
    return samples


def memory_sample(torch):
    stats = torch.cuda.memory_stats()
    return {
        name: stats.get(name)
        for name in (
            "num_alloc_retries",
            "num_ooms",
            "num_sync_all_streams",
            "num_device_alloc",
            "num_device_free",
            "inactive_split_bytes.all.current",
            "allocated_bytes.all.current",
            "reserved_bytes.all.current",
        )
    }


def screen_worker():
    sys.path.insert(0, os.getcwd())
    import torch

    from scripts.benchmarks.reference import recording

    observations = []

    class TimedInterval(recording.RecordingCallback):
        def on_step_end(self, args, state, control, **kwargs):
            super().on_step_end(args, state, control, **kwargs)
            observations.append(
                {
                    "step": state.global_step,
                    "clock": time.monotonic(),
                    "allocator": memory_sample(torch),
                    "threads": host_sample(),
                }
            )
            if state.global_step == recording.MEASURED_FROM_STEP - 1:
                clock_mark("window-start", time.monotonic())
            elif state.global_step == args.max_steps:
                clock_mark("window-end", time.monotonic())
                folder = Path(os.environ["QWEN_WINDOW_DIR"])
                (folder / f"rank-{os.environ['RANK']}.steps.json").write_text(json.dumps(observations))

    with patch.object(recording, "RecordingCallback", TimedInterval):
        recording.main()


def cached_banks(operand):
    """Account for both a packed (values, scales) pair and a control with two orientations."""
    if hasattr(operand, "forward") and hasattr(operand, "dx"):
        return operand.forward, operand.dx
    return (operand,)


def install_annotation(context, owner, method, wrapped):
    """Keep the Transformers checkpoint wrapper outermost and restore it exactly on exit."""
    if method == "forward" and isinstance(owner, type):
        from halo.models.gradient_checkpointing import patch_layer_forward

        context.enter_context(patch.object(owner, method, owner.forward))
        patch_layer_forward(owner, wrapped)
    else:
        if isinstance(inspect.getattr_static(owner, method), staticmethod):
            wrapped = staticmethod(wrapped)
        context.enter_context(patch.object(owner, method, wrapped))


def capture():
    sys.path.insert(0, os.getcwd())

    import torch
    from transformers import Trainer
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen

    from halo.callbacks.balancing import BalancingBiasCallback
    from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
    from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
    from halo.distributed.expert_parallel.moe_layer import backward_overlap, compute, layer
    from halo.kernels import qwen35_replay_graph as replay
    from halo.model_loading.liger import qwen3_5_flce
    from halo.models import gated_delta_recompute
    from halo.models import qwen35_trunk_graph as trunk
    from halo.models.gradient_checkpointing import in_backward_pass
    from halo.optimizers.adamw_bf16 import AdamWBF16
    from halo.trainers.parallelism import grad_clipping, grad_sync
    from halo.trainers.sft import DistributedSFTTrainer
    from scripts.benchmarks.reference import recording

    folder = Path(os.environ["QWEN_TRACE_DIR"])
    rank = int(os.environ["RANK"])
    target = int(os.environ.get("QWEN_TRACE_STEP", "6"))
    prefix = folder / f"rank-{rank}"
    extra = defaultdict(list)
    counters = Counter()

    def snapshot():
        return {
            name: Counter(getattr(obj, "stats", {}))
            for name, obj in (("trunk", trunk._trunks), ("decoder", trunk.decoder_replay_graphs))
        }

    def instrument(context, owner, method, phase):
        original = getattr(owner, method)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            label = phase
            if method == "_expert_base_proj":
                label = "EXPERT_" + args[2].upper()
            elif method == "_project":
                weight = args[2]
                if kwargs.get("transpose") or weight.stride(1) == 1:
                    label = "EXPERT_DX"
                else:
                    label = "EXPERT_GATE_UP" if weight.shape[1] == 2048 else "EXPERT_DOWN"
            if method in ("forward", "_expert_base_proj", "_project") and in_backward_pass():
                label = "BACKWARD/" + label
            with torch.profiler.record_function("qwen/" + label):
                result = original(*args, **kwargs)
            if owner is trunk.TrunkGraphs:
                counters["trunk_attempt"] += 1
                counters["trunk_hit" if result is not None else "trunk_miss"] += 1
            if owner is trunk._Segment and hasattr(args[0], "inputs"):
                counters["trunk_staged_bytes"] += sum(x.nbytes for x in args[0].inputs)
                counters["trunk_cloned_bytes"] += sum(x.nbytes for x in result)
            if method == "quack_loss":
                counters["quack_ce_rows"] += args[0].shape[0]
                counters["quack_ce_row_limit"] = args[5]
            if method == "quack_rmsnorm":
                counters["quack_rms_calls"] += 1
            if method == "take_gate_up":
                counters["gate_miss" if result is None else "gate_hit"] += 1
            if method == "resolve_routing_sort_plan":
                counts = args[2]
                if isinstance(counts, (tuple, list)):
                    extra["routing"].append({"layer": getattr(args[0], "layer_idx", None), "counts": list(counts)})
            return result

        install_annotation(context, owner, method, wrapped)

    # Separate worker process; the measured screen and official processes never install these wrappers.
    class ProfileInterval(recording.RecordingCallback):
        def on_pre_optimizer_step(self, args, state, control, model, optimizer, **kwargs):
            # Inventory the preceding step, outside the timed interval. DTensor.numel()
            # is the global size. Count only each rank's local storage.
            if state.global_step != target - 2:
                return
            storage = Counter()
            seen = set()

            def count(role, tensor):
                if tensor is None or not torch.is_tensor(tensor):
                    return
                local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
                raw = local.untyped_storage()
                key = (local.device, raw.data_ptr())
                if key not in seen:
                    storage[f"{role}/{local.device.type}/{local.dtype}"] += raw.nbytes()
                    seen.add(key)

            self.expert_ptrs = set()
            for param_name, param in model.named_parameters():
                if param.ndim == 3 and param_name.rsplit(".", 1)[-1] in ("gate_up_proj", "down_proj"):
                    self.expert_ptrs.add(param.data_ptr())
                count("master", param)
                count("grad", param.grad)
            for state_dict in optimizer.state.values():
                for name, value in state_dict.items():
                    count(name, value)
            shadows = sys.modules.get("halo.kernels.expert_shadow")
            if shadows is not None:
                for entry in shadows._shadows.values():
                    count("bf16_expert_bank", entry.value)
            fp8 = sys.modules.get("halo.kernels.fp8_expert")
            for _, _, operand in getattr(getattr(fp8, "_weights", None), "_entries", {}).values():
                for bank in cached_banks(operand):
                    if bank is not None:
                        count("fp8_expert_bank", bank[0])
                        count("fp8_expert_scales", bank[1])
            self.storage_bytes = dict(storage)
            self.graph_pool_bytes = sum(
                segment["total_size"]
                for segment in torch.cuda.memory_snapshot()
                if segment["device"] == torch.cuda.current_device()
                and tuple(segment.get("segment_pool_id") or (0, 0)) != (0, 0)
            )

        def on_step_end(self, args, state, control, **kwargs):
            step = state.global_step
            if step == target:
                torch.cuda.synchronize()
                self.mark.__exit__(None, None, None)
                self.allocator_after = memory_sample(torch)
                self.threads_after = host_sample()
                self.prof.stop()
                self.context.close()
            super().on_step_end(args, state, control, **kwargs)
            if step == target - 1:
                self.started = time.monotonic()
                clock_mark("window-start", self.started)
                self.before = snapshot()
                self.allocator_before = memory_sample(torch)
                self.threads_before = host_sample()
                self.context = ExitStack()
                # Count actual Python-requested master conversions in both expert
                # projection paths, including transpose views in dX. Autocast within
                # libraries remains visible in the raw ATen trace.
                native_to = torch.Tensor.to

                def trace_to(tensor, *args, **kwargs):
                    dtype = kwargs.get("dtype", args[0] if args else None)
                    if (
                        dtype is torch.bfloat16
                        and tensor.ndim == 3
                        and tensor.dtype == torch.float32
                        and tensor.data_ptr() in self.expert_ptrs
                    ):
                        phase = "BACKWARD" if in_backward_pass() else "FORWARD"
                        with torch.profiler.record_function(f"qwen/EXPERT_WEIGHT_CAST/{phase}"):
                            output = native_to(tensor, *args, **kwargs)
                        counters[f"{phase}_bank_casts"] += 1
                        counters[f"{phase}_cast_read_bytes"] += tensor.nbytes
                        counters[f"{phase}_cast_write_bytes"] += output.nbytes
                        return output
                    return native_to(tensor, *args, **kwargs)

                self.context.enter_context(patch.object(torch.Tensor, "to", trace_to))
                for owner, methods in (
                    (Trainer, {"get_batch_samples": "DATA", "log": "METRICS"}),
                    (DistributedSFTTrainer, {"compute_loss": "FWD_AND_LOSS"}),
                    (qwen.Qwen3_5MoeDecoderLayer, {"forward": "DECODER"}),
                    (torch.autograd, {"backward": "BWD"}),
                    (torch.nn.Module, {"zero_grad": "ZERO_GRAD"}),
                    (qwen.Qwen3_5MoeAttention, {"forward": "FULL_ATTN"}),
                    (qwen.Qwen3_5MoeGatedDeltaNet, {"forward": "GDN"}),
                    (AdamWBF16, {"step": "OPTIMIZER"}),
                    (BalancingBiasCallback, {"on_step_end": "BIAS_UPDATE"}),
                    (gated_delta_recompute, {"quack_rmsnorm": "QUACK_RMS"}),
                    (qwen3_5_flce, {"_head_loss": "LOSS", "quack_loss": "QUACK_CE"}),
                    (backward_overlap, {"dispatched_gate_up": "DISPATCHED_GATE", "take_gate_up": "GATE_REUSE"}),
                    (trunk.TrunkGraphs, {"run": "TRUNK_GRAPH"}),
                    (trunk._Segment, {"run": "TRUNK_REPLAY"}),
                    (replay.DecoderReplayGraphs, {"run": "DECODER_GRAPH"}),
                    (replay._Replay, {"backward": "DECODER_GRAPH_BACKWARD"}),
                    (grad_sync.GradientSyncMixin, {"_run_deferred_grad_sweep": "GRAD_SYNC"}),
                    (grad_clipping, {"local_grad_norm_sq": "CLIP_LOCAL_NORM", "clip_coefficient": "CLIP_SCALE"}),
                    (grad_clipping.GradientClippingMixin, {"_compute_global_grad_norm": "CLIP_GLOBAL_NORM"}),
                    (EPQwen3_5MoELayer, {"_route_hidden_states": "ROUTER", "_shared_expert_output": "SHARED_EXPERT"}),
                    (
                        DeepEPDispatcher,
                        {
                            "dispatch": "DeepEP/DISPATCH",
                            **({"dispatch_fp8": "DeepEP/FP8"} if hasattr(DeepEPDispatcher, "dispatch_fp8") else {}),
                            "combine": "DeepEP/COMBINE",
                            "combine_backward": "DeepEP/REVERSE_COMBINE",
                            "dispatch_backward_async": "DeepEP/REVERSE_DISPATCH",
                        },
                    ),
                    (layer, {"resolve_routing_sort_plan": "ROUTE_SORT"}),
                    (compute, {"resolve_routing_sort_plan": "ROUTE_SORT"}),
                    (
                        compute.EPExpertComputeMixin,
                        {"_expert_base_proj": "EXPERT_PROJ", "_cast_expert_weight": "EXPERT_WEIGHT_CAST"},
                    ),
                    (
                        backward_overlap,
                        {
                            "_project": "EXPERT_PROJ",
                            "grouped_mm_grads": "EXPERT_DW",
                            "packed_glu_forward": "EXPERT_GLU",
                            "packed_glu_backward": "EXPERT_GLU_BACKWARD",
                        },
                    ),
                ):
                    for method, phase in methods.items():
                        instrument(self.context, owner, method, phase)
                self.prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                )
                self.prof.start()
                self.mark = torch.profiler.record_function("qwen/STEP")
                self.mark.__enter__()
            elif step == target:
                path = str(prefix) + ".json.gz"
                self.prof.export_chrome_trace(path)
                with gzip.open(path, "rt") as f:
                    result = ledger(json.load(f))
                after = snapshot()
                free, total = torch.cuda.mem_get_info()
                result.update(
                    rank=rank,
                    step=step,
                    capture_seconds=time.monotonic() - self.started,
                    execution_counters=dict(counters),
                    allocator=[self.allocator_before, self.allocator_after],
                    threads=[self.threads_before, self.threads_after],
                    graph_delta={k: dict(v - self.before[k]) for k, v in after.items()},
                    previous_step_storage_bytes=self.storage_bytes,
                    previous_step_graph_pool_bytes=self.graph_pool_bytes,
                    routing=extra["routing"],
                    free_bytes=free,
                    total_bytes=total,
                    allocated_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(),
                )
                Path(str(prefix) + ".summary.json").write_text(json.dumps(result))
                clock_mark("window-end", time.monotonic())

    with patch.object(recording, "RecordingCallback", ProfileInterval):
        recording.main()


if __name__ == "__main__":
    if "QWEN_TRACE_DIR" in os.environ:
        capture()
    else:
        screen_worker()
