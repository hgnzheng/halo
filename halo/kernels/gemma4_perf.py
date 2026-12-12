"""Opt-in per-rank counters and NVTX ranges for Gemma training."""

import json
import os
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import torch

from halo.env import env_str


class Gemma4PerfLedger:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.rank = int(os.environ.get("RANK", 0))
        self.step = 0
        self.fsdp_units = 0
        self.media_bytes = 0
        self.media_isolated_bytes = 0
        self.batches = []
        self.attention = Counter()
        self.experts = []
        self.comm_bytes = Counter()
        self.group_bytes = Counter()
        self.media_calls = Counter()
        self.comm_supported = True
        self.memory = {}

    def record_fsdp_group(self, module, role):
        group = module._get_fsdp_state()._fsdp_param_group
        if group is None:
            return
        self.fsdp_units += 1
        for attr, label, operand in (
            ("_all_gather_comm", "allgather", "output_tensor"),
            ("_reduce_scatter_comm", "reduce_scatter", "input_tensor"),
        ):
            comm = getattr(group, attr, None)
            if comm is None:
                self.comm_supported = False
                continue
            setattr(group, attr, _CountCollective(self, comm, role, label, operand))

    def record_memory(self, phase):
        free, total = torch.cuda.mem_get_info()
        self.memory[phase] = {
            "device_free": free,
            "device_total": total,
            "allocator_retries": torch.cuda.memory_stats().get("num_alloc_retries", 0),
            "allocated": torch.cuda.memory_allocated(),
            "reserved": torch.cuda.memory_reserved(),
        }

    def flush_step(self):
        if not self.batches:
            return
        self.record_memory("after_optimizer")
        self.step += 1
        record = {
            "rank": self.rank,
            "step": self.step,
            "batch_shapes": self.batches,
            "tokens": sum(batch * seq for batch, seq in self.batches),
            "attention": self.attention,
            "expert_layers": self.experts,
            "fsdp_unit_count": self.fsdp_units,
            "media_managed_bytes": self.media_bytes,
            "media_isolated_bytes": self.media_isolated_bytes,
            "media_forward_calls": self.media_calls,
            "fsdp_payload_bytes": self.comm_bytes if self.comm_supported else None,
            "fsdp_payload_bytes_by_group": self.group_bytes if self.comm_supported else None,
            "memory_bytes": self.memory,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"rank-{self.rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        for values in (
            self.batches,
            self.attention,
            self.experts,
            self.comm_bytes,
            self.group_bytes,
            self.media_calls,
            self.memory,
        ):
            values.clear()


class _CountCollective:
    def __init__(self, ledger, comm, role, label, operand):
        self.ledger = ledger
        self.comm = comm
        self.role = role
        self.label = label
        self.operand = operand

    def __getattr__(self, name):
        return getattr(self.comm, name)

    def __call__(self, *args, **kwargs):
        tensor = kwargs[self.operand] if self.operand in kwargs else args[int(self.operand == "input_tensor")]
        size = tensor.numel() * tensor.element_size()
        self.ledger.comm_bytes[self.label] += size
        self.ledger.group_bytes[f"{self.role}/{self.label}"] += size
        with profile_span(f"gemma4/fsdp/{self.role}/{self.label}"):
            return self.comm(*args, **kwargs)


_directory = env_str("HALO_OPT_GEMMA4_PERF_DIR")
ledger = Gemma4PerfLedger(_directory) if _directory else None


@contextmanager
def profile_span(name):
    """Emit the same range to Nsight and the Kineto CPU/CUDA correlation trace."""
    with torch.profiler.record_function(name), torch.cuda.nvtx.range(name):
        yield


def nvtx_range(name):
    """Return the original function when diagnostics are disabled."""
    if ledger is None:
        return lambda function: function
    return profile_span(name)


def profile_module(module, name):
    """Keep the installed checkpoint wrapper intact when profiling a module."""
    spans = []

    def start(module, args):
        span = profile_span(name)
        span.__enter__()
        spans.append(span)

    def stop(module, args, output):
        if spans:
            spans.pop().__exit__(None, None, None)

    module.register_forward_pre_hook(start)
    module.register_forward_hook(stop, always_call=True)


def install_decoder_ranges(model):
    """Mark dense decoder operations after model and projection replacements have run."""
    for module in model.modules():
        names = {base.__name__ for base in type(module).__mro__}
        # The graph-aware MLP marks its own launch. An output hook there would
        # require the decoder to wait for the dense stream before dispatch.
        if "Gemma4TextMLP" in names and not hasattr(module, "_halo_graph_pool"):
            profile_module(module, "gemma4/dense_mlp")
        if "Gemma4TextAttention" in names:
            profile_module(module, "gemma4/attention/block")
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                projection = getattr(module, attr, None)
                if projection is not None:
                    profile_module(projection, f"gemma4/attention/proj/{attr}")
