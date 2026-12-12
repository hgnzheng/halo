"""Local BF16 adjoint between DeepEP combine and dispatch for top-six Lightning routes."""

import torch
import triton
import triton.language as tl

from halo.kernels.nemotron_precision import bf16


@triton.jit(do_not_specialize=["rows", "stride"])
def _route_backward(Received, Expert, Scales, Tokens, Slots, DE, DR, rows, stride, BLOCK: tl.constexpr):
    j = tl.program_id(0).to(tl.int64)
    token = tl.load(Tokens + j).to(tl.int64)
    slot = tl.load(Slots + j).to(tl.int64)
    valid = (token >= 0) & (token < rows) & (slot >= 0) & (slot < rows * 6)
    scale = tl.load(Scales + j, valid, 0).to(tl.float32)
    dot = tl.full((BLOCK,), 0, tl.float32)
    for start in tl.static_range(0, 2688, BLOCK):
        i = start + tl.arange(0, BLOCK)
        keep = i < 2688
        grad = tl.load(Received + token * stride + i, keep & valid, 0).to(tl.float32)
        x = tl.load(Expert + j * 2688 + i, keep & valid, 0).to(tl.float32)
        tl.store(DE + j * 2688 + i, bf16(grad * scale), keep)
        dot += grad * x
    # Each local expert assignment owns a unique top-k slot. Match the BF16 scale's gradient dtype.
    tl.store(DR + slot, bf16(tl.sum(dot, 0)).to(tl.float32), valid)


def route_backward(received, expert, scales, token_indices, sorted_slots):
    """Use the unique slot numbers from a RoutingSortPlan to return expert and unsorted gate gradients."""
    n = token_indices.numel()
    if (
        received.ndim != 2
        or received.shape[1] != 2688
        or expert.shape != (n, 2688)
        or scales.shape != (n,)
        or token_indices.shape != (n,)
        or sorted_slots.shape != (n,)
        or token_indices.dtype != torch.int64
        or sorted_slots.dtype != torch.int32
        or any(t.dtype != torch.bfloat16 for t in (received, expert, scales))
        or any(t.device != received.device for t in (expert, scales, token_indices, sorted_slots))
    ):
        raise ValueError("Expected BF16 Lightning rows and a top-six routing sort plan")
    if received.stride(-1) != 1:
        received = received.contiguous()
    de = expert.new_empty(expert.shape)
    dr = received.new_zeros((len(received), 6), dtype=torch.float32)
    if n:
        _route_backward[(n,)](
            received,
            expert.contiguous(),
            scales.contiguous(),
            token_indices.contiguous(),
            sorted_slots.contiguous(),
            de,
            dr,
            len(received),
            received.stride(0),
            1024,
        )
    return de, dr
