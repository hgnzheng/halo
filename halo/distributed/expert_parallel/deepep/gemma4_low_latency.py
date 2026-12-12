"""Adapt DeepEP's per-expert low-latency buffers to Gemma's differentiable token dispatcher."""

from dataclasses import dataclass

import torch

HIDDEN = 2816
WIRE = 3072
EXPERTS = 128
LOCAL = 16
TOP_K = 8


def _encode(x, ids, weights, rank, capacity):
    # The first padding group has a fixed maximum of 7. E4M3 represents every
    # octal digit times 64 exactly, so only the activation is quantized.
    n = len(x)
    wire = x.new_zeros(n, WIRE)
    wire[:, :HIDDEN] = x
    key = torch.arange(n, device=x.device) + rank * capacity
    wire[:, HIDDEN] = 7
    shifts = torch.arange(11, device=x.device) * 3
    wire[:, HIDDEN + 1 : HIDDEN + 6] = (key[:, None] >> shifts[:5]) & 7
    wire[:, HIDDEN + 6 : HIDDEN + 30] = ((ids[..., None] >> shifts[:3]) & 7).flatten(1)
    bits = weights.contiguous().view(torch.int32)
    wire[:, HIDDEN + 30 : HIDDEN + 118] = ((bits[..., None] >> shifts) & 7).flatten(1)
    return wire


def _decode(meta):
    digits = meta.round().long()
    shifts = torch.arange(11, device=meta.device) * 3
    key = (digits[:, 1:6] << shifts[:5]).sum(1)
    ids = (digits[:, 6:30].reshape(-1, TOP_K, 3) << shifts[:3]).sum(2)
    weights = (digits[:, 30:118].reshape(-1, TOP_K, 11) << shifts).sum(2).int().view(torch.float32)
    return key, ids, weights


def _positions(counts, capacity):
    # Group-major indices for just the valid rows. Each peer can send at most
    # one copy of any token to each expert.
    sizes = tuple(counts.tolist())
    if len(sizes) != LOCAL or any(n < 0 or n > capacity * 8 for n in sizes):
        raise RuntimeError("Invalid DeepEP low-latency expert counts")
    e = torch.arange(LOCAL, device=counts.device).repeat_interleave(counts.long(), output_size=sum(sizes))
    row = torch.arange(len(e), device=e.device) - (counts.cumsum(0) - counts)[e]
    return sizes, e, row


@dataclass
class Route:
    ids: torch.Tensor
    key: torch.Tensor
    counts: tuple
    expert: torch.Tensor
    row: torch.Tensor
    handle: tuple
    capacity: int
    reverse: tuple | None = None


def dispatch(buffer, capacity, x, ids, weights):
    """Collective. Return one compact row per assignment and the original top-k slot of each row."""
    wire = _encode(x, ids, weights, buffer.rank, capacity)
    (values, scales), counts, handle, _, _ = buffer.low_latency_dispatch(
        wire,
        ids,
        capacity,
        EXPERTS,
        use_fp8=True,
        round_scale=False,
        use_ue8m0=False,
    )
    sizes, e, r = _positions(counts, capacity)
    # Gather before converting. The dense receive capacity is 16 times the balanced volume.
    q = values.view(torch.uint8)[e, r].view(torch.float8_e4m3fn)
    decoded = (q.float().view(-1, WIRE // 128, 128) * scales[e, r, :, None]).flatten(1)
    key, routes, rw = _decode(decoded[:, HIDDEN:])
    match = routes == (e[:, None] + buffer.rank * LOCAL)
    torch._assert_async((match.sum(1) == 1).all(), "DeepEP lost a Gemma route")
    local = torch.where(match, e[:, None], -1).to(ids.dtype)
    # Both native buffers are recycled. Persist only the compact rows and layout.
    saved = tuple(t.clone() if torch.is_tensor(t) else t for t in handle)
    route = Route(ids, key, sizes, e, r, saved, capacity)
    return decoded[:, :HIDDEN].bfloat16().contiguous(), local, rw, route, sizes


def dispatch_grad(buffer, grad, route):
    """Collective. Match another dispatch by source rank and token, never by arrival order."""
    wire = _encode(grad, route.ids, torch.zeros_like(route.ids, dtype=torch.float32), buffer.rank, route.capacity)
    values, counts, handle, _, _ = buffer.low_latency_dispatch(
        wire,
        route.ids,
        route.capacity,
        EXPERTS,
        use_fp8=False,
    )
    sizes, e, r = _positions(counts, route.capacity)
    if sizes != route.counts:
        raise RuntimeError("DeepEP backward changed the expert counts")
    recv = values[e, r]
    key, _, _ = _decode(recv[:, HIDDEN:])
    source = e * 32768 + key
    target = route.expert * 32768 + route.key
    order = source.argsort()
    mapping = order[target.argsort().argsort()]
    torch._assert_async((source[mapping] == target).all(), "DeepEP backward changed the token layout")
    return recv[mapping, :HIDDEN].contiguous(), (e[mapping], r[mapping], handle)


def combine(buffer, x, route, *, reverse=None, dr=None):
    """Collective. Return weighted activations or input gradients, with FP32 router gradients in padding."""
    e, r, handle = (route.expert, route.row, route.handle) if reverse is None else reverse
    packed = x.new_empty((LOCAL, route.capacity * 8, WIRE))
    packed[e, r, :HIDDEN] = x
    packed[e, r, HIDDEN:] = 0
    if dr is not None:
        # Each top-k slot is nonzero on exactly one expert. Sum its four
        # unsigned bytes independently through the BF16 combine without rounding.
        packed[e, r, HIDDEN : HIDDEN + 4 * TOP_K] = dr.contiguous().view(torch.uint8).to(x.dtype)
    ones = torch.ones_like(route.ids, dtype=torch.float32)
    out, _, _ = buffer.low_latency_combine(packed, route.ids, ones, handle)
    result = out[:, :HIDDEN].clone(memory_format=torch.contiguous_format)
    if dr is None:
        return result
    router = out[:, HIDDEN : HIDDEN + 4 * TOP_K].to(torch.uint8).contiguous().view(torch.float32)
    return result, router
