"""Attribute a synchronized Kineto step to Gemma operations using CPU launch correlations."""

import argparse
import heapq
import json
import math
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

_STEP = ".step.6"
_ACTIVITY = {"kernel", "gpu_memcpy", "gpu_memset"}
_RUNTIME = {"cuda_runtime", "cuda_driver"}
_PHASES = {
    "ep_dispatch": "dispatch",
    "ep.dispatch": "dispatch",
    "ep_combine": "combine",
    "ep.combine": "combine",
    "ep_combine_backward": "reverse_combine",
    "ep_dispatch_backward": "reverse_dispatch",
    "ep_dispatch_wait": "reverse_dispatch",
    "route_sort": "routing",
    "weighted_unpermute": "routing",
    "route_backward": "routing",
    "glu": "expert_glu",
    "glu_backward": "expert_glu",
    "gate_up": "expert_fwd",
    "down": "expert_fwd",
    "expert_output_recompute": "expert_recompute",
    "expert_repack": "expert_recompute",
    "expert_input_grad": "expert_dgrad",
    "down_dx": "expert_dgrad",
    "gate_up_dx": "expert_dgrad",
    "expert_weight_grad": "expert_wgrad",
    "down_dw": "expert_wgrad",
    "gate_up_dw": "expert_wgrad",
    "gemma4/dense_mlp": "dense_mlp",
    "gemma4/lm_head_and_loss": "flce",
    "gemma4/grad_norm": "grad_norm",
    "gemma4/clipping": "grad_norm",
    "gemma4/optimizer_step": "optimizer",
    "gemma4/embeddings": "embedding",
    "gemma4/zero_grad": "zero_grad",
}
_HOST = {
    "aten::nonzero",
    "aten::item",
    "aten::_local_scalar_dense",
    "cudaStreamSynchronize",
    "cudaDeviceSynchronize",
    "cudaMalloc",
    "cudaFree",
    "cuModuleLoad",
    "cudaMemcpyDtoH",
}


def _component(name):
    if name.startswith("FSDP::") or name.startswith("gemma4/fsdp/"):
        if "all_gather" in name or name.endswith("/allgather"):
            return "fsdp_allgather"
        if "post_backward_reduce" in name or name.endswith("/reduce_scatter"):
            return "fsdp_reduce_scatter"
        return "fsdp_other"
    if name.startswith("gemma4/attention/proj/"):
        return "attention_projections"
    if name.startswith(("gemma4/attention/", "gemma4/rope/")):
        return "attention"
    if name.startswith("gemma4/router"):
        return "router"
    return _PHASES.get(name)


def _duration(event):
    t, d = event["ts"], event["dur"]
    if not math.isfinite(t) or not math.isfinite(d) or d < 0:
        raise ValueError(f"Invalid interval for {event['name']}")
    return t, t + d


class _Scopes:
    """Resolve an instant on a CPU thread to its innermost active component."""

    def __init__(self, scopes):
        self.index = {}
        grouped = defaultdict(list)
        for event, component in scopes:
            begin, end = _duration(event)
            if begin < end:
                grouped[event["pid"], event["tid"]].append((begin, end, component))
        for thread, spans in grouped.items():
            changes = defaultdict(list)
            for begin, end, component in spans:
                changes[begin].append((end - begin, end, component))
                changes[end]
            times, labels, live = [], [], []
            for instant, starts in sorted(changes.items()):
                for span in starts:
                    heapq.heappush(live, span)
                while live and live[0][1] <= instant:
                    heapq.heappop(live)
                times.append(instant)
                labels.append(live[0][2] if live else None)
            self.index[thread] = times, labels

    def lookup(self, event):
        series = self.index.get((event["pid"], event["tid"]))
        if series:
            index = bisect_right(series[0], event["ts"]) - 1
            if index >= 0:
                return series[1][index]
        return None


def _launch_owners(events):
    cpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in {"cpu_op", "user_annotation"}]
    marked = [(e, c) for e in cpu if (c := _component(e["name"]))]
    # Kineto emits paired fwdbwd flow endpoints at the start of the forward op and
    # its corresponding autograd node, even when backward uses a different thread.
    forwards = _Scopes(marked)
    sources = {}
    destinations = defaultdict(set)
    for e in events:
        if e.get("cat") == "fwdbwd":
            flow = e["pid"], e["id"]
            if e["ph"] == "s":
                sources[flow] = forwards.lookup(e)
            elif e["ph"] == "f":
                destinations[e["pid"], e["tid"], e["ts"]].add(flow)
    backward = []
    for e in cpu:
        key = e["pid"], e["tid"], e["ts"]
        if key in destinations:
            owners = {sources.get(i) for i in destinations[key]}
            if len(owners) == 1 and (owner := owners.pop()):
                backward.append((e, owner))
    # Explicit ranges within custom backward bodies override the enclosing autograd owner.
    coverage = _Scopes(marked + backward)
    external, correlation = {}, {}
    for e in cpu:
        args = e.get("args", {})
        if "External id" in args and (owner := coverage.lookup(e)):
            external[args["External id"]] = owner
    for e in events:
        if e.get("cat") in _RUNTIME and e.get("ph") == "X":
            args = e.get("args", {})
            if "correlation" in args and (owner := coverage.lookup(e) or external.get(args.get("External id"))):
                correlation[args["correlation"]] = owner
    return external, correlation


def _dependency_evidence(events, window, begin, end):
    """Report the sync API evidence within the marker on the captured process."""
    counts = Counter()
    arg_keys = defaultdict(set)
    flows = Counter()
    for event in events:
        if event.get("pid") != window["pid"] or not begin <= event.get("ts", -math.inf) < end:
            continue
        if event["ph"] in {"s", "t", "f"}:
            flows[event.get("cat", "uncategorized")] += 1
        if event["ph"] == "X" and event.get("cat") in _RUNTIME:
            name = event["name"]
            if any(term in name for term in ("EventRecord", "StreamWaitEvent", "EventSynchronize")):
                counts[name] += 1
                arg_keys[name].update(event.get("args", {}))
    # A CUPTI launch correlation is local to one API call. It is not an event
    # handle shared by an EventRecord and subsequent StreamWaitEvent calls.
    return {
        "synchronization_api_calls": dict(counts),
        "synchronization_api_arg_keys": {name: sorted(keys) for name, keys in arg_keys.items()},
        "flow_endpoints_on_host": dict(flows),
        "exposed_critical_path_ms": None,
        "unresolved_dependencies": [
            "Recorded-event to waiting-stream edges",
            "Cross-rank collective and DeepEP device dependencies",
        ],
    }


def summarize(trace, metadata):
    events = trace["traceEvents"]
    windows = [
        e for e in events if e.get("name", "").endswith(_STEP) and e.get("cat") == "user_annotation" and e.get("ph") == "X"
    ]
    if len(windows) != 1 or metadata["step"] != 6:
        raise ValueError("Expected one complete synchronized step 6")
    begin, end = _duration(windows[0])
    if end <= begin:
        raise ValueError("Empty step")
    event_span = metadata.get("cuda_event_span_ms")
    if event_span is not None and (not math.isfinite(event_span) or event_span < 0):
        raise ValueError("Invalid CUDA event span")
    external, correlation = _launch_owners(events)
    categories = {
        *_PHASES.values(),
        "attention",
        "attention_projections",
        "router",
        "other",
        "fsdp_allgather",
        "fsdp_reduce_scatter",
        "fsdp_other",
    }
    rows = {
        c: {"kernel_ms": 0.0, "copy_memset_ms": 0.0, "kernel_calls": 0, "solo_device_ms": 0.0, "active_ms": 0.0}
        for c in sorted(categories)
    }
    other = defaultdict(float)
    host = Counter()
    changes = defaultdict(Counter)
    host_changes = defaultdict(Counter)
    changes[begin]
    changes[end]
    for e in events:
        if e.get("ph") != "X":
            continue
        category = e.get("cat")
        name = e["name"]
        if e.get("pid") == windows[0]["pid"] and category in {"cpu_op", "user_annotation", *_RUNTIME}:
            label = _PHASES.get(name)
            if name in _HOST:
                label = name
                if begin <= e["ts"] < end:
                    host[name] += 1
            if label == "dispatch" or label in _HOST:
                t, u = _duration(e)
                a, b = max(begin, t), min(end, u)
                if a < b:
                    host_changes[a][label] += 1
                    host_changes[b][label] -= 1
                    changes[a]
                    changes[b]
        if category not in _ACTIVITY or str(e["args"]["device"]) != str(metadata["device"]):
            continue
        t, u = _duration(e)
        a, b = max(begin, t), min(end, u)
        if b <= a:
            continue
        args = e["args"]
        owner = correlation.get(args.get("correlation")) or external.get(args.get("External id")) or "other"
        row = rows[owner]
        ms = (b - a) / 1000
        if category == "kernel":
            row["kernel_calls"] += 1
            row["kernel_ms"] += ms
        else:
            row["copy_memset_ms"] += ms
        if owner == "other":
            other[name] += ms
        changes[a][owner] += 1
        changes[b][owner] -= 1
    if not sum(row["kernel_calls"] for row in rows.values()):
        raise ValueError("Step contains no GPU kernels on the selected device")
    active, previous = Counter(), begin
    on_host, host_ms, gaps = Counter(), Counter(), Counter()
    shared = idle = return_during_wgrad = 0.0
    for t, delta in sorted(changes.items()):
        ms = (t - previous) / 1000
        if len(active) == 1:
            rows[next(iter(active))]["solo_device_ms"] += ms
        elif active:
            shared += ms
        else:
            idle += ms
            # Partition gaps by the complete set of concurrent host ranges.
            # Nested item/sync calls must not double-charge elapsed time.
            if ms:
                gaps[" + ".join(sorted(on_host)) or "unclassified"] += ms
        for label in on_host:
            host_ms[label] += ms
        if t in host_changes:
            on_host.update(host_changes[t])
            on_host = +on_host
        if "expert_wgrad" in active and "reverse_dispatch" in active:
            return_during_wgrad += ms
        for owner in active:
            rows[owner]["active_ms"] += ms
        active.update(delta)
        active = +active
        previous = t
    return {
        "rank": metadata["rank"],
        "device": metadata["device"],
        "step": metadata["step"],
        "point": metadata["point"],
        "head": metadata["head"],
        "row": metadata["row"],
        "world_size": metadata["world_size"],
        "step_wall_ms": (end - begin) / 1000,
        "cuda_event_span_ms": event_span,
        "dependencies": _dependency_evidence(events, windows[0], begin, end),
        "components": rows,
        "cross_component_overlap_ms": shared,
        "idle_device_ms": idle,
        "reverse_dispatch_with_wgrad_ms": return_during_wgrad,
        "other_gpu_activity_ms_by_name": dict(sorted(other.items(), key=lambda x: -x[1])),
        "host_call_counts": dict(host),
        "host_active_ms": dict(host_ms),
        "idle_device_ms_by_host_activity": dict(gaps),
        "definitions": {
            "host_active_ms": "Union per host label across threads. Labels may overlap device work and each other.",
            "idle_device_ms_by_host_activity": "Disjoint portions of device idle time by concurrent host ranges. "
            "Dispatch includes layout and enqueue. A simultaneous host range does not establish causality.",
            "cuda_event_span_ms": "Elapsed device-clock time between the two events recorded by the step callback.",
            "exposed_critical_path_ms": "Unavailable. Per-stream activity and launch correlations do not resolve "
            "CUDA event dependencies or peer-rank work.",
            "kernel_ms": "Sum of device kernel durations, including concurrent kernels.",
            "active_ms": "Union of device activity intervals for this component, including copies and memsets.",
            "solo_device_ms": "Device-active time unique to this component. Excludes host-side waiting and cross-component overlap.",
            "idle_device_ms": "Step wall time without recorded device activity, including waits and profiling overhead.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Read this PyTorch profiler JSON trace.")
    parser.add_argument("--metadata", type=Path, required=True, help="Read this rank's training step metadata.")
    parser.add_argument("--out", type=Path, required=True, help="Write the timing summary to this JSON file.")
    args = parser.parse_args()
    result = summarize(json.loads(args.trace.read_bytes()), json.loads(args.metadata.read_bytes()))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
