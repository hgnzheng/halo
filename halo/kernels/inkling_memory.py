"""Per-process allocation and graph budgets for single-device Mini LoRA training."""

import logging

import torch

from halo.kernels.inkling_retention import head_reserve

GIB = 1 << 30
# Leave room for the CUDA context, libraries and allocations outside the caching allocator.
EXTERNAL_RESERVE = 3 * GIB


def allocator_limit(total, fraction):
    """Honor an existing tighter allocation ceiling, including a smaller device partition."""
    target = (115 if total >= 100 * GIB else 68) * GIB
    return min(int(fraction * total), min(total, target) - EXTERNAL_RESERVE)


def limit_mini_allocations(device):
    """Set the allocator ceiling before placement, including warmup and capture attempts."""
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = torch.cuda.memory.get_per_process_memory_fraction(device)
    limit = allocator_limit(total, fraction)
    if limit <= 0:
        raise ValueError("Insufficient device capacity for Mini training")
    if limit < int(total * fraction):
        torch.cuda.memory.set_per_process_memory_fraction(limit / total, device)
    logging.getLogger(__name__).info("Mini CUDA allocator ceiling %d bytes on %s", limit, device)
    return limit


def capture_capacity(free, reserved, limit):
    """Only the smaller of physical and allocator headroom can fund a graph."""
    physical = free + reserved
    return physical if limit is None else min(limit, physical)


def message_output_bytes(tokens, width, readers, passes, element_size):
    """Four messages per recurrent layer on every pass after the first."""
    return tokens * width * 4 * readers * (passes - 1) * element_size


def checkpoint_message_outputs(x, config, limit):
    """Keep the two message banks only if they fit in 1/40 of the process budget."""
    if limit is None:
        return False
    readers = config.loop_layer_index_end - config.loop_layer_index_start
    size = message_output_bytes(x.shape[0] * x.shape[1], x.shape[2], readers, config.loop_num_passes, x.element_size())
    return size > limit // 40


def prefer_packed_experts(tokens, limit, chunked, static):
    """Estimate dense Mini storage before loading. Packed weights must decode to the same BF16 bits."""
    if limit is None or tokens <= 0:
        return False
    # The released model occupies about 49.2 GiB. Reserve 50 GiB for its BF16
    # parameters, plus checkpoint boundaries and one layer's routed workspace.
    model_bytes = 50 * GIB
    activation_bytes = tokens * (1 << 20)
    return model_bytes + activation_bytes + head_reserve(tokens, 200058, chunked, static) > limit
