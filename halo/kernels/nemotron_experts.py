"""Lightning expert permutations and weight gradients over the live rows of each expert."""

from functools import cache

import torch
import triton
import triton.language as tl

from halo.kernels.cuda_nvrtc.runtime import warmed
from halo.kernels.grouped_mm import grouped_product
from halo.kernels.moe_permute import weighted_unpermute_grads
from halo.kernels.moe_route_sort import RECEIVE_COUNTS_DISAGREE, RoutingSortPlan, build_routing_sort_plan
from halo.kernels.nemotron_activation import expert_activation, expert_activation_backward


def receive_plan(x, ids, experts, counts):
    """Build the reusable DeepEP maps and optionally gather BF16 rows in the same launch."""
    module = warmed("moe", x)
    slots = ids.numel()
    if (
        module is None
        or not slots
        or slots >= 2**31 - 256
        or ids.shape != (len(x), 6)
        or ids.dtype not in (torch.int32, torch.long)
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or not 1 <= experts <= 256
        or not (capacity := module.capacity("route", 256))
    ):
        return build_routing_sort_plan(ids, experts, counts), None
    # DeepEP has already supplied this tuple on the host. No device count is read back.
    live = sum(counts)
    if not 0 < live <= slots:
        return build_routing_sort_plan(ids, experts, counts), None
    blocks = min(capacity, (slots + 255) // 256)
    hist = ids.new_empty((blocks, 256), dtype=torch.int32)
    ends = hist.new_empty(experts + 1)
    inverse = hist.new_empty(ids.shape)
    order = hist.new_empty(live)
    tokens = ids.new_empty(live, dtype=torch.long)
    groups = torch.empty_like(tokens)
    ordered = x.new_empty((live, x.size(1)))
    module.launch(
        "route",
        blocks,
        256,
        (
            None,
            None,
            ids.long().contiguous(),
            None,
            x,
            ordered,
            hist,
            ends,
            inverse,
            order,
            len(x),
            6,
            experts,
            x.size(1),
            x.stride(0),
            live,
            tokens,
            groups,
        ),
        cooperative=True,
    )
    torch._assert_async(ends[-1] == live, RECEIVE_COUNTS_DISAGREE)
    return RoutingSortPlan(tokens, order, groups, ends[:-1], inverse), ordered


@triton.jit(do_not_specialize=["n_slots", "n_rows"])
def _permute_gates(Weights, Slots, Out, n_slots, n_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + row, row < n_rows, n_slots)
    value = tl.load(Weights + slot, slot < n_slots, 0.0)
    tl.store(Out + row, value, row < n_rows)


def permute_gates(weights, plan):
    """Gather the BF16 gates directly, including zero gates for each aligned tail."""
    if not weights.is_cuda:
        return plan.permute_weights(weights).bfloat16()
    slots = plan.sorted_slots
    gates = weights.new_empty(slots.numel(), dtype=torch.bfloat16)
    _permute_gates[(triton.cdiv(len(slots), 256),)](
        weights.contiguous(), slots, gates, weights.numel(), len(slots), 256
    )
    return gates


@triton.jit(do_not_specialize=["n_slots"])
def _scatter_grads(
    Grad,
    Expert,
    Gates,
    Rows,
    Slots,
    DE,
    DW,
    n_slots,
    STRIDE: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.load(Slots + row)
    live = slot < n_slots
    src = tl.load(Rows + row).to(tl.int64)
    gate = tl.load(Gates + row).to(tl.float32)
    dot = tl.zeros((BLOCK,), tl.float32)
    for base in tl.static_range(0, HIDDEN, BLOCK):
        col = base + tl.arange(0, BLOCK)
        valid = live & (col < HIDDEN)
        dy = tl.load(Grad + src * STRIDE + col, valid, 0.0).to(tl.float32)
        y = tl.load(Expert + row * HIDDEN + col, valid, 0.0).to(tl.float32)
        tl.store(DE + row * HIDDEN + col, gate * dy, col < HIDDEN)
        dot += dy * y
    # Match the BF16 gate operand's adjoint before handing FP32 gradients to DeepEP.
    tl.store(DW + slot, tl.sum(dot, 0).to(tl.bfloat16).to(tl.float32), live)


def scatter_grads(grad, expert, gates, rows, slots, shape):
    """Scatter the route dot products to the original top-k slots during expert-gradient expansion."""
    dw = grad.new_zeros(shape, dtype=torch.float32)
    if not grad.is_cuda:
        de, dg = weighted_unpermute_grads(grad, expert, gates, rows)
        live = slots < dw.numel()
        dw.view(-1).index_copy_(0, slots[live].long(), dg[live].float())
        return de, dw
    de = torch.empty_like(expert)
    module = warmed("moe", grad)
    if (
        module is not None
        and len(rows)
        and grad.stride(-1) == 1
        and rows.dtype == torch.long
        and slots.dtype == torch.int32
        and grad.dtype == expert.dtype == gates.dtype == torch.bfloat16
        and all(t.is_contiguous() for t in (expert, gates, rows, slots))
    ):
        module.launch(
            "scatter_grad",
            len(rows),
            256,
            (grad, expert, gates, rows, slots, de, dw, dw.numel(), len(grad), grad.stride(0), grad.size(1)),
        )
        return de, dw
    _scatter_grads[(len(rows),)](
        grad, expert, gates, rows, slots, de, dw, dw.numel(), grad.stride(0), grad.size(1), 1024
    )
    return de, dw


@triton.jit
def _ragged_dw(
    X,
    SF,
    Rows,
    DY,
    Ends,
    LiveEnds,
    DW,
    M: tl.constexpr,
    N: tl.constexpr,
    SX: tl.constexpr,
    SS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # A tile owns the entire reduction. Empty experts store zeros without reading an input row.
    expert = tl.program_id(2)
    start = tl.load(Ends + expert - 1, expert > 0, 0)
    end = tl.load(LiveEnds + expert)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for base in range(start, end, BK):
        k = base + tl.arange(0, BK)
        valid = k < end
        if SF is not None:
            # BM divides 128, so a tile needs just one scale per receive row.
            src = tl.load(Rows + k, valid, 0).to(tl.int64)
            scale = tl.load(SF + src * SS + tl.program_id(0) * BM // 128, valid, 0.0)
            q = tl.load(X + src[:, None] * SX + m[None, :], valid[:, None] & (m[None, :] < M), 0.0)
            a = (q.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
        else:
            a = tl.load(X + k[:, None].to(tl.int64) * SX + m[None, :], valid[:, None] & (m[None, :] < M), 0)
            r = tl.maximum(a.to(tl.float32), 0.0)
            a = (r * r).to(tl.bfloat16)
        b = tl.load(DY + k[:, None].to(tl.int64) * N + n[None, :], valid[:, None] & (n[None, :] < N), 0)
        acc = tl.dot(tl.trans(a), b, acc)
    out = (expert.to(tl.int64) * M + m[:, None]) * N + n[None, :]
    tl.store(DW + out, acc, (m[:, None] < M) & (n[None, :] < N))


def ragged_dw(x, dy, ends, live_ends, *, scales=None, rows=None, relu2=False):
    """Compute Xᵀ dY by expert. Decode FP8 or square positive preactivations in the reduction tile."""
    if scales is None and not relu2:
        # The BF16 up projection already owns a compact operand. Keep its native reduction order.
        return grouped_product(x.T, dy, offs=ends)
    m, n = x.size(1), dy.size(1)
    out = dy.new_empty((ends.numel(), m, n))
    grid = (triton.cdiv(m, 64), triton.cdiv(n, 128), len(ends))
    _ragged_dw[grid](
        x,
        scales,
        rows,
        dy,
        ends,
        live_ends,
        out,
        m,
        n,
        x.stride(0),
        0 if scales is None else scales.stride(0),
        64,
        128,
        32,
        num_warps=4,
    )
    return out


@cache
@torch.no_grad()
def warm_expert_backward(device, hidden, intermediate, wire_width, fp8):
    """Warm both dW layouts and the slot scatter before the first collective."""
    gates = torch.zeros((128, 6), dtype=torch.float32, device=device)
    slots = torch.arange(128, dtype=torch.int32, device=device)
    rows = slots.long()
    ends = slots.new_full((1,), 128)
    dy = torch.zeros((128, wire_width), dtype=torch.bfloat16, device=device)[:, :hidden]
    de = dy.new_zeros((128, hidden))
    _permute_gates[(1,)](gates, slots, dy.new_empty(128), gates.numel(), 128, 256)
    scatter_grads(dy, de, dy.new_zeros(128), rows, slots, gates.shape)
    stride = triton.cdiv(intermediate, 128) * 128 if fp8 else intermediate
    pre = dy.new_zeros((128, stride))[:, :intermediate]
    expert_activation(pre)
    dh, _ = expert_activation_backward(pre, pre)
    ragged_dw(pre, de, ends, ends, relu2=True)
    if fp8:
        data = dy.new_zeros((128, wire_width), dtype=torch.float8_e4m3fn)[:, :hidden]
        scales = gates.new_ones((128, wire_width // 128))[:, : hidden // 128]
        ragged_dw(data, dh, ends, ends, scales=scales, rows=rows)
    else:
        ragged_dw(de, dh, ends, ends)
