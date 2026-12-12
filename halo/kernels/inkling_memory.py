"""Per-process allocation and graph budgets for single-device Mini LoRA training."""

import logging

import torch

from halo.hardware import physical_budget
from halo.kernels.inkling_retention import head_reserve

logger = logging.getLogger(__name__)


def limit_mini_allocations(device, total, available):
    """Respect both the physical reserve and any tighter allocator limit before placement."""
    fraction = torch.cuda.memory.get_per_process_memory_fraction(device)
    limit = min(int(total * fraction), available + torch.cuda.memory_reserved(device))
    if available <= 0 or limit <= 0:
        raise ValueError("Insufficient free device memory for Mini training")
    if limit < int(total * fraction):
        torch.cuda.memory.set_per_process_memory_fraction(limit / total, device)
    logger.info("Mini CUDA allocator ceiling %d bytes on %s", limit, device)
    return limit


def capture_capacity(free, reserved, limit, total):
    """Only the smaller of physical and allocator headroom can fund a graph."""
    physical = physical_budget(free + reserved, total)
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


def prefer_packed_experts(tokens, limit, chunked, static, config=None):
    """Estimate dense Mini storage before loading. The defaults describe the released text decoder."""
    if limit is None or tokens <= 0:
        return False
    width = getattr(config, "hidden_size", 2304)
    layers = getattr(config, "num_hidden_layers", 24)
    experts = getattr(config, "n_routed_experts", 128)
    inner = getattr(config, "moe_intermediate_size", 1152)
    routes = getattr(config, "num_experts_per_tok", 8)
    vocab = getattr(config, "unpadded_vocab_size", 200058)
    # Three routed matrices per expert. Allow twelve square projections per
    # physical layer for attention, messages and shared experts.
    params = layers * width * (3 * experts * inner + 12 * width) + 2 * width * vocab
    # Two FP32 checkpoint inputs per visit and one routed layer's BF16 workspace.
    visits = layers + (getattr(config, "loop_num_passes", 3) - 1) * (
        getattr(config, "loop_layer_index_end", 18) - getattr(config, "loop_layer_index_start", 6)
    )
    activations = tokens * width * (2 * visits * 4 + routes * 8 * 2)
    return 2 * params + activations + head_reserve(tokens, vocab, chunked, static) > limit
