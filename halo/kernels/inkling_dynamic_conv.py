"""Four-tap causal convolution with frozen channel weights and differentiable per-token weights."""

import torch
import triton
import triton.language as tl

from halo.kernels import inkling_mini


@triton.jit
def _dynamic_conv(
    X,
    Static,
    Dyn,
    Mask,
    Pos,
    DY,
    Out,
    DDyn,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    MASKED: tl.constexpr,
    PACKED: tl.constexpr,
    BACK: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    HALO: tl.constexpr = False,
    WS: tl.constexpr = None,
    DS: tl.constexpr = None,
    MS: tl.constexpr = None,
    PS: tl.constexpr = 1,
):
    t = tl.program_id(0).to(tl.int64) * T + tl.arange(0, T)
    head, batch = tl.program_id(1), tl.program_id(2).to(tl.int64)
    c = tl.arange(0, C)
    base = batch * S
    channel = head * D + c
    width = H * D
    off = (base + t[:, None]) * width + channel[None, :]
    valid = (t[:, None] < S) & (c[None, :] < D)
    xbase = batch * XS[0] + channel[None, :] * XS[2]
    gradbase = batch * GS[0] + channel[None, :] * GS[2]
    if WS is None:
        WS = (H * D, 1)
    if DS is None:
        DS = (S * H * 4, H * 4, 1)
    if MS is None:
        MS = (S, 1)
    dyn_base = batch * DS[0] + head * 4 * DS[2]
    mask_base = batch * MS[0]
    if HALO:
        # Each source token occurs in up to four neighboring windows. Load the
        # T+3 source rows once, then shift the tile in registers/shared memory.
        lane = tl.arange(0, T)
        src_tile = tl.program_id(0).to(tl.int64) * T + tl.arange(0, 2 * T) - 3
        in_src = (src_tile >= 0) & (src_tile < S) & (tl.arange(0, 2 * T) < T + 3)
        values = tl.load(X + xbase + src_tile[:, None] * XS[1], in_src[:, None] & (c[None, :] < D), 0).to(tl.float32)
        own = tl.gather(values, (lane[:, None] + 3) + tl.zeros((T, C), tl.int32), 0)
        if MASKED:
            values *= tl.load(Mask + mask_base + src_tile * MS[1], in_src, 0)[:, None].to(tl.float32)
        if BACK:
            dest_tile = tl.program_id(0).to(tl.int64) * T + tl.arange(0, 2 * T)
            in_dest = (dest_tile < S) & (tl.arange(0, 2 * T) < T + 3)
            grads = (
                tl.load(DY + gradbase + dest_tile[:, None] * GS[1], in_dest[:, None] & (c[None, :] < D), 0).to(
                    tl.float32
                )
                / 3.0
            )
    else:
        own = tl.load(X + xbase + t[:, None] * XS[1], valid, 0).to(tl.float32)
    acc = tl.full((T, C), 0.0, tl.float32)
    if BACK:
        if HALO:
            grad = tl.gather(grads, lane[:, None] + tl.zeros((T, C), tl.int32), 0)
        else:
            grad = tl.load(DY + gradbase + t[:, None] * GS[1], valid, 0).to(tl.float32) / 3.0
    if PACKED:
        pos = tl.load(Pos + t * PS, t < S, 0)
    for lag in tl.static_range(4):
        src = t - lag
        reach = (src >= 0) & (t < S)
        if PACKED:
            reach = reach & (pos >= lag)
        if HALO:
            prev = tl.gather(values, (lane[:, None] + 3 - lag) + tl.zeros((T, C), tl.int32), 0)
            prev = tl.where(reach[:, None], prev, 0.0)
        else:
            prev = tl.load(X + xbase + src[:, None] * XS[1], reach[:, None] & (c[None, :] < D), 0).to(tl.float32)
            if MASKED:
                prev *= tl.load(Mask + mask_base + src * MS[1], reach, 0).to(tl.float32)[:, None]
        static = tl.load(Static + lag * WS[0] + channel * WS[1], c < D, 0).to(tl.float32)
        if BACK:
            # Each program owns all channels of one head, so d(dynamic) needs no atomics.
            dslot = ((base + t) * H + head) * 4 + lag
            tl.store(DDyn + dslot, tl.sum(grad * prev, 1), t < S)
            dest = t + lag
            keep = dest < S
            if PACKED:
                keep = keep & (tl.load(Pos + dest * PS, keep, 0) >= lag)
            if HALO:
                dy = tl.gather(grads, (lane[:, None] + lag) + tl.zeros((T, C), tl.int32), 0)
                dy = tl.where(keep[:, None], dy, 0.0)
            else:
                dy = (
                    tl.load(DY + gradbase + dest[:, None] * GS[1], keep[:, None] & (c[None, :] < D), 0).to(tl.float32)
                    / 3.0
                )
            dynamic = tl.load(Dyn + dyn_base + dest * DS[1] + lag * DS[2], keep, 0).to(tl.float32)
            acc += dy * (dynamic[:, None] + static[None, :])
        else:
            dynamic = tl.load(Dyn + dyn_base + t * DS[1] + lag * DS[2], t < S, 0).to(tl.float32)
            acc += prev * (dynamic[:, None] + static[None, :])
    if BACK:
        if MASKED:
            acc *= tl.load(Mask + mask_base + t * MS[1], t < S, 0).to(tl.float32)[:, None]
        result = grad + acc
    else:
        result = (own + acc) / 3.0
    tl.store(Out + off, result, valid)


def _launch(x, static, dyn, mask, pos, dy):
    b, s, width = x.shape
    heads = dyn.shape[-1] // 4
    d = width // heads
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    ddyn = torch.empty_like(dyn, memory_format=torch.contiguous_format) if dy is not None else out
    _dynamic_conv[(triton.cdiv(s, 8), heads, b)](
        x,
        static,
        dyn,
        x if mask is None else mask,
        x if pos is None else pos,
        x if dy is None else dy,
        out,
        ddyn,
        s,
        heads,
        d,
        mask is not None,
        pos is not None,
        dy is not None,
        8,
        triton.next_power_of_2(d),
        x.stride(),
        x.stride() if dy is None else dy.stride(),
        inkling_mini.options.w13_conv,
        static.stride(),
        dyn.stride(),
        None if mask is None else mask.stride(),
        1 if pos is None else pos.stride(-1),
        enable_fp_fusion=False,
    )
    return out, ddyn


class DynamicConv4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, static, dyn, mask, pos):
        ctx.save_for_backward(x, static, dyn, mask, pos)
        return _launch(x, static, dyn, mask, pos, None)[0]

    @staticmethod
    def backward(ctx, dy):
        dx, ddyn = _launch(*ctx.saved_tensors, dy)
        return dx, None, ddyn, None, None
