"""Native SM90 ragged-M FP8 projections for frozen Inkling-2-Mini experts.

Banks are in matmul order [E,K,N]. CUTLASS reads B column-major, so the
physical forward storage is contiguous [E,N,K]. DeepGEMM reads contiguous [E,K,N] in backward.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels import inkling_grouped_dx as grouped_dx
from halo.kernels import inkling_mini
from halo.kernels.inkling_fp8_dx import TransposeScratch, expert_at
from halo.kernels.inkling_fp8_reference import quantize_rows_cpu
from halo.kernels.inkling_grouped_dx import _store_block
from halo.kernels.inkling_projection_cache import frozen_product
from halo.kernels.inkling_scaled_grouped import scaled_grouped_mm
from halo.kernels.moe_permute import gather_reduce_rows


@triton.jit
def _gate_terms(g, u, G: tl.constexpr, U: tl.constexpr):
    tg = libdevice.tanh(g * (1.0 / G))
    tu = libdevice.tanh(u * (1.0 / U))
    sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-g))
    return tg, tu, sig


@triton.jit
def _quant_kernel(
    X,
    Q,
    S,
    R: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    G: tl.constexpr,
    U: tl.constexpr,
    BLOCK: tl.constexpr,
    Channels=None,
    Ends=None,
    E: tl.constexpr = 0,
    BE: tl.constexpr = 1,
    RowExpert=None,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    p = X + row * R + j * C
    x = tl.load(p, j < N, 0).to(tl.float32)
    if G > 0:
        up = tl.load(p + N * C, j < N, 0).to(tl.float32)
        tg, tu, sig = _gate_terms(x, up, G, U)
        # Match the stock BF16 activation rounding, entirely in registers.
        x = (((G * tg) * sig) * (U * tu)).to(tl.bfloat16).to(tl.float32)
    if E:
        expert = expert_at(row, Ends, E, BE) if RowExpert is None else tl.load(RowExpert + row).to(tl.int32)
        x *= tl.load(Channels + expert * N + j, j < N, 0)
    peak = tl.max(tl.abs(x), 0)
    scale = tl.where(peak == 0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
    q = x * tl.div_rn(1.0, scale)
    tl.store(Q + row * N + j, q, j < N)
    tl.store(S + row, scale)


@triton.jit
def _gate_grad(g, u, dh, G: tl.constexpr, U: tl.constexpr):
    tg, tu, sig = _gate_terms(g, u, G, U)
    cg = G * tg
    dg = dh * (U * tu) * (sig * tl.fma(-tg, tg, 1.0) + cg * (1.0 - sig) * sig)
    du = dh * (cg * sig) * tl.fma(-tu, tu, 1.0)
    return dg, du


@triton.jit
def _gate_backward(P, DH, DP, SIZE, N: tl.constexpr, G: tl.constexpr, U: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    idx = (i // N) * (2 * N) + i % N
    g = tl.load(P + idx, i < SIZE, 0).to(tl.float32)
    u = tl.load(P + idx + N, i < SIZE, 0).to(tl.float32)
    dh = tl.load(DH + i, i < SIZE, 0).to(tl.float32)
    dg, du = _gate_grad(g, u, dh, G, U)
    tl.store(DP + idx, dg, i < SIZE)
    tl.store(DP + idx + N, du, i < SIZE)


@triton.jit
def _quant_gate_grad(
    P,
    DH,
    Q,
    S,
    N: tl.constexpr,
    G: tl.constexpr,
    U: tl.constexpr,
    BLOCK: tl.constexpr,
    Channels=None,
    Ends=None,
    E: tl.constexpr = 0,
    BE: tl.constexpr = 1,
    RowExpert=None,
    DHR: tl.constexpr = None,
    DHC: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    base = row * (2 * N) + j
    g = tl.load(P + base, j < N, 0).to(tl.float32)
    u = tl.load(P + base + N, j < N, 0).to(tl.float32)
    dh = tl.load(DH + row * (N if DHR is None else DHR) + j * DHC, j < N, 0).to(tl.float32)
    dg, du = _gate_grad(g, u, dh, G, U)
    dg = dg.to(tl.bfloat16).to(tl.float32)
    du = du.to(tl.bfloat16).to(tl.float32)
    if E:
        expert = expert_at(row, Ends, E, BE) if RowExpert is None else tl.load(RowExpert + row).to(tl.int32)
        ptr = Channels + expert * (2 * N) + j
        dg *= tl.load(ptr, j < N, 0)
        du *= tl.load(ptr + N, j < N, 0)
    peak = tl.max(tl.maximum(tl.abs(dg), tl.abs(du)), 0)
    scale = tl.where(peak == 0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
    inv = tl.div_rn(1.0, scale)
    tl.store(Q + base, dg * inv, j < N)
    tl.store(Q + base + N, du * inv, j < N)
    tl.store(S + row, scale)


@triton.jit
def _scatter_codes(X, Inv, Q, S, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    # One quantization per token. Each slot owns a distinct sorted output row.
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + j, j < N, 0).to(tl.float32)
    peak = tl.max(tl.abs(x), 0)
    scale = tl.where(peak == 0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
    codes = (x * tl.div_rn(1.0, scale)).to(tl.float8e4nv)
    for k in tl.static_range(K):
        dst = tl.load(Inv + row * K + k).to(tl.int64)
        tl.store(Q + dst * N + j, codes, j < N)
        tl.store(S + dst, scale)


@triton.jit
def _gate_operand(
    P, DH, Dest, Q, S, N: tl.constexpr, PAD: tl.constexpr, G: tl.constexpr, U: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    dst = tl.load(Dest + row).to(tl.int64)
    block = tl.program_id(1)
    j = block * BLOCK + tl.arange(0, BLOCK)
    base = row * (2 * N) + j
    g = tl.load(P + base).to(tl.float32)
    u = tl.load(P + base + N).to(tl.float32)
    dh = tl.load(DH + dst * N + j).to(tl.float32)
    dg, du = _gate_grad(g, u, dh, G, U)
    _store_block(dg.to(tl.bfloat16).to(tl.float32), Q, S, dst, j, block, 2 * N, PAD)
    _store_block(du.to(tl.bfloat16).to(tl.float32), Q, S, dst, j + N, block + N // BLOCK, 2 * N, PAD)


def block_input_grad(dy, pre, ends, caps, down, gate, inv_map, weights, token_idx, expert):
    dst, groups = grouped_dx.aligned_rows(ends, len(pre))
    dw = None
    if weights is not None:
        operand, dw = grouped_dx.weighted_operand(dy, dst, groups, weights, token_idx, expert)
    else:
        operand = grouped_dx.down_operand(dy, dst, groups)
    dh = grouped_dx.grouped_dx(operand, *down, groups)
    n = dh.size(1)
    q, scales = grouped_dx.operand(dst, groups, 2 * n)
    tile = grouped_dx.TILE
    _gate_operand[(len(dst), n // tile)](
        pre, dh, dst, q, scales, n, len(groups), *caps, tile, num_warps=1, enable_fp_fusion=False
    )
    dx = grouped_dx.grouped_dx((q, scales), *gate, groups)
    if inv_map is None:
        return dx.index_select(0, dst), dw
    # Skip the intermediate BF16 unpadding pass over every routed gradient.
    return gather_reduce_rows(dx, dst.index_select(0, inv_map.flatten()).view_as(inv_map)), dw


@triton.jit
def _gather_quantized(Codes, Scales, Token, Routed, RoutedScale, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(Token + row).to(tl.int64)
    j = tl.arange(0, BLOCK)
    codes = tl.load(Codes + token * N + j, j < N, 0)
    tl.store(Routed + row * N + j, codes, j < N)
    tl.store(RoutedScale + row, tl.load(Scales + token))


def quantize_rows(x, caps=None, *, channels=None, ends=None, row_expert=None):
    rows, width = x.shape
    if caps is not None and (width % 2 or min(caps) <= 0):
        raise ValueError("expected packed gate/up rows of even width and positive softcaps")
    n = width if caps is None else width // 2
    q = torch.empty((rows, n), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(rows, device=x.device, dtype=torch.float32)
    if rows:
        g, u = caps or (0.0, 0.0)
        e = 0 if channels is None else channels.shape[0]
        _quant_kernel[(rows,)](
            x,
            q,
            s,
            *x.stride(),
            n,
            g,
            u,
            triton.next_power_of_2(n),
            channels,
            ends,
            e,
            triton.next_power_of_2(max(e, 1)),
            row_expert,
            num_warps=inkling_mini.options.w13_quant_warps,
            enable_fp_fusion=False,
        )
    return q, s


def quantize_gate_grad(pre, dh, caps, channels, ends, row_expert=None):
    """Round the SwiGLU derivatives to BF16, apply dX channel scales, quantize the concatenated row."""
    rows, width = dh.shape
    q = torch.empty(pre.shape, device=pre.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(rows, device=pre.device, dtype=torch.float32)
    e = 0 if channels is None else len(channels)
    if rows:
        _quant_gate_grad[(rows,)](
            pre,
            dh,
            q,
            scale,
            width,
            *caps,
            triton.next_power_of_2(width),
            channels,
            ends,
            e,
            triton.next_power_of_2(max(1, e)),
            row_expert,
            *dh.stride(),
            num_warps=inkling_mini.options.w13_quant_warps,
            enable_fp_fusion=False,
        )
    return q, scale


def gate_backward(pre, dh, caps):
    pre, dh = pre.contiguous(), dh.contiguous()
    dp = torch.empty_like(pre)
    if dh.numel():
        _gate_backward[(triton.cdiv(dh.numel(), 256),)](
            pre, dh, dp, dh.numel(), dh.shape[1], *caps, 256, enable_fp_fusion=False
        )
    return dp


@dataclass(frozen=True)
class WeightBank:
    weight: torch.Tensor
    scale: torch.Tensor
    weight_dx: torch.Tensor
    scale_dx: torch.Tensor
    scratch: TransposeScratch | None = None


@triton.jit
def _pack_channels(
    W,
    Codes,
    Scales,
    SE: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    CHANNELS: tl.constexpr,
):
    # Read a tile in the loader's strided layout. Only the final [E,N,K] codes
    # reach device memory. FP32 absmax and rounding are independent per channel.
    tile = tl.program_id(0).to(tl.int64)
    expert = tile // tl.cdiv(N, CHANNELS)
    start = tile % tl.cdiv(N, CHANNELS) * CHANNELS
    channel = start + tl.arange(0, CHANNELS)
    k = tl.arange(0, BLOCK)
    valid = (channel[:, None] < N) & (k[None, :] < K)
    ptr = W + expert * SE + channel[:, None] * SN + k[None, :] * SK
    x = tl.load(ptr, valid, 0).to(tl.float32)
    peak = tl.max(tl.abs(x), 1)
    scale = tl.where(peak == 0, 1.0, tl.maximum(peak / 448.0, 1.1754943508222875e-38))
    row = expert * N + channel
    tl.store(Codes + row[:, None] * K + k[None, :], x * tl.div_rn(1.0, scale)[:, None], valid)
    tl.store(Scales + row, scale, channel < N)


def pack_channels(rows):
    groups, channels, width = rows.shape
    if rows.device.type == "cpu":
        codes, scales = quantize_rows_cpu(rows.flatten(0, 1))
        return codes.view_as(rows).mT, scales.view(groups, channels)
    codes = torch.empty(rows.shape, device=rows.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((groups, channels), device=rows.device, dtype=torch.float32)
    block = triton.next_power_of_2(width)
    tile = 1 if rows.stride(-1) == 1 else max(1, 16384 // block)
    _pack_channels[(groups * triton.cdiv(channels, tile),)](
        rows, codes, scales, *rows.stride(), channels, width, block, tile, num_warps=8, enable_fp_fusion=False
    )
    return codes.mT, scales


@torch.no_grad()
def pack_weight(w, *, shared=True, scratch=None, block_dx=False):
    """Use the same codes and scales for both passes unless a block cache was explicitly requested."""
    if not shared:
        raise ValueError("Independent FP8 transpose quantization is unsupported")
    if w.requires_grad or w.dtype != torch.bfloat16 or w.ndim != 3:
        raise ValueError("expected a frozen 3D BF16 expert weight")
    e, k, n = w.shape
    if not (0 < e < 1024) or min(k, n) < 16 or k % 16 or n % 16:
        raise ValueError("expected <1024 experts and 16-element-aligned widths")

    weight, scale = pack_channels(w.mT)
    if block_dx:
        dx, scale_dx = grouped_dx.pack_dx(w)
        return WeightBank(weight, scale, dx, scale_dx)
    return WeightBank(weight, scale, weight.mT, scale, scratch or TransposeScratch(weight.mT))


def _project(x, b, sb, ends, caps=None, *, token_idx=None, inv_map=None, counts=None, name=None):
    if x.ndim != 2 or x.dtype != torch.bfloat16 or x.device != b.device or x.size(1) != b.size(1) * (2 if caps else 1):
        raise ValueError("activation shape, dtype or device does not match the expert bank")
    if ends.shape != (len(b),) or ends.dtype != torch.int32 or ends.device != x.device or not ends.is_contiguous():
        raise ValueError("expected one contiguous int32 cumulative end per expert on the activation device")
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1
    if (
        token_idx is not None
        and x.is_cuda
        and x.is_contiguous()
        and inv_map is not None
        and inv_map.is_contiguous()
        and inv_map.shape == (len(x), 8)
        and token_idx.numel() == inv_map.numel()
    ):
        q = x.new_empty((token_idx.numel(), x.size(1)), dtype=torch.float8_e4m3fn)
        sa = x.new_empty(token_idx.numel(), dtype=torch.float32)
        _scatter_codes[(len(x),)](
            x,
            inv_map,
            q,
            sa,
            x.size(1),
            8,
            triton.next_power_of_2(x.size(1)),
            num_warps=inkling_mini.options.w13_quant_warps,
            enable_fp_fusion=False,
        )
        return scaled_grouped_mm(q, b, sa, sb, ends)
    q, sa = quantize_rows(x, caps)
    if token_idx is not None:
        # Only the first projection sees identical inputs across all of a token's routes.
        routed = q.new_empty((token_idx.numel(), q.size(1)))
        routed_scale = sa.new_empty(token_idx.numel())
        if token_idx.numel():
            _gather_quantized[(token_idx.numel(),)](
                q.view(torch.uint8),
                sa,
                token_idx,
                routed.view(torch.uint8),
                routed_scale,
                q.size(1),
                triton.next_power_of_2(q.size(1)),
            )
        q, sa = routed, routed_scale
    if not len(q):
        return torch.empty((0, b.size(2)), device=q.device, dtype=torch.bfloat16)
    return scaled_grouped_mm(q, b, sa, sb, ends)


def _input_grad(dy, weight, channels, ends, scratch, row_expert=None):
    if not len(dy):
        return dy.new_empty((0, weight.size(-1)))
    if scratch is not None:
        q, scale = quantize_rows(dy, channels=channels, ends=ends, row_expert=row_expert)
        return scratch.project(q, weight, scale, ends)
    return _project(dy, weight, channels, ends)


class _FP8FrozenGroupedMM(torch.autograd.Function):
    """Straight-through activation quantization. Frozen weights have no dW."""

    @staticmethod
    def forward(ctx, x, ends, bank, caps=None):
        ctx.caps = caps
        ctx.scratch = bank.scratch
        ctx.save_for_backward(ends, bank.weight_dx, bank.scale_dx, x if caps else None)
        return frozen_product(_project, x, bank.weight, bank.scale, ends, caps)

    @staticmethod
    def backward(ctx, dy):
        ends, b, sb, pre = ctx.saved_tensors
        dx = _input_grad(dy, b, sb, ends, ctx.scratch)
        if pre is not None:
            dx = gate_backward(pre, dx, ctx.caps)
        return (dx, None, None, None)[: len(ctx.needs_input_grad)]


class _FP8ExpertPair(torch.autograd.Function):
    """SM90 FP8 forward and dX. Emit the gate derivative directly into the next FP8 GEMM's input."""

    @staticmethod
    def forward(
        ctx, x, ends, gate, down, caps, token_idx=None, inv_map=None, row_expert=None, counts=None, weights=None
    ):
        if weights is not None and (down.scale_dx.ndim != 3 or token_idx is None or inv_map is None):
            raise ValueError("Routed weights require block-scaled input gradients and both routing maps")
        ctx.down_scratch, ctx.gate_scratch = down.scratch, gate.scratch
        ctx.counts = counts
        pre = frozen_product(
            _project,
            x,
            gate.weight,
            gate.scale,
            ends,
            token_idx=token_idx,
            inv_map=inv_map,
            counts=counts,
            name="fp8_gate_fwd",
        )
        out = frozen_product(_project, pre, down.weight, down.scale, ends, caps, counts=counts, name="fp8_down_fwd")
        ctx.save_for_backward(
            pre,
            ends,
            gate.weight_dx,
            gate.scale_dx,
            down.weight_dx,
            down.scale_dx,
            inv_map,
            row_expert,
            weights,
            token_idx if weights is not None else None,
            out if weights is not None else None,
        )
        ctx.caps = caps
        return gather_reduce_rows(out, inv_map, weights) if weights is not None else out

    @staticmethod
    def backward(ctx, dy):
        pre, ends, gate_dx, gate_scale, down_dx, down_scale, inv_map, row_expert, weights, token_idx, expert = (
            ctx.saved_tensors
        )
        if ctx.counts is not None:
            for name in ("fp8_down_dx", "fp8_gate_dx"):
                ctx.counts[name] = ctx.counts.get(name, 0) + 1
        if down_scale.ndim == 3 and len(dy):
            dx, dw = block_input_grad(
                dy,
                pre,
                ends,
                ctx.caps,
                (down_dx, down_scale),
                (gate_dx, gate_scale),
                inv_map,
                weights,
                token_idx,
                expert,
            )
            return (dx, None, None, None, None, None, None, None, None, dw)[: len(ctx.needs_input_grad)]
        dh = _input_grad(dy, down_dx, down_scale, ends, ctx.down_scratch, row_expert)
        rows, width = dh.shape
        if not rows:
            dx = dy.new_zeros((0 if inv_map is None else len(inv_map), gate_dx.size(-1)))
            return (dx,) + (None,) * (len(ctx.needs_input_grad) - 1)
        shared = ctx.gate_scratch is not None
        q, scale = quantize_gate_grad(pre, dh, ctx.caps, gate_scale if shared else None, ends, row_expert)
        if shared:
            dx = ctx.gate_scratch.project(q, gate_dx, scale, ends)
        else:
            dx = scaled_grouped_mm(q, gate_dx, scale, gate_scale, ends)
        if inv_map is not None:
            dx = gather_reduce_rows(dx, inv_map)
        return (dx,) + (None,) * (len(ctx.needs_input_grad) - 1)


@dataclass(frozen=True)
class FrozenExperts:
    gate: WeightBank | None
    down: WeightBank | None
    caps: tuple
    dense_layer: object = None

    def __call__(self, x, ends, *, token_idx=None, inv_map=None, row_expert=None, counts=None, weights=None):
        if self.gate and self.down:
            return _FP8ExpertPair.apply(
                x,
                ends,
                self.gate,
                self.down,
                self.caps,
                token_idx,
                inv_map,
                row_expert if inkling_mini.options.w13_row_ids else None,
                counts,
                weights,
            )
        if self.gate is None:
            pre = self.dense_layer._expert_base_proj(x, "gate_up_proj", ends, x.dtype)
        else:
            pre = _FP8FrozenGroupedMM.apply(x, ends, self.gate, None)
        if self.down is None:
            act = self.dense_layer._glu_combine_packed(pre)
            return self.dense_layer._expert_base_proj(act, "down_proj", ends, x.dtype)
        return _FP8FrozenGroupedMM.apply(pre, ends, self.down, self.caps)


def require_frozen_expert_layer(layer):
    if (
        layer.ep_size != 1
        or layer.expert_tp_size != 1
        or not layer._use_grouped_mm
        or layer.has_frozen_banks
        or layer._expert_lora_attrs
        or (layer._lowp and layer._lowp.enabled)
        or type(layer.act_fn).__name__ != "Inkling2LoopSoftcappedSwiGLU"
    ):
        raise ValueError("FP8 MoE requires single-device dense grouped Inkling experts without expert adapters")
    params = dict(layer.expert_named_params())
    if set(params) != {"gate_up_proj", "down_proj"} or any(
        type(p) is not torch.nn.Parameter
        or p.requires_grad
        or p.grad is not None
        or p.dtype != torch.bfloat16
        or not p.is_cuda
        for p in params.values()
    ):
        raise ValueError("FP8 MoE requires two materialized, frozen BF16 expert parameters")
    if torch.cuda.get_device_capability(layer.down_proj.device) != (9, 0):
        raise ValueError("FP8 MoE requires SM90")


def install_frozen_experts(layer, cleanup, mode="full", projections="both", scratches=None, *, block_dx=False):
    if mode not in {"full", "layers_mid", "adaptive"} or projections not in {"both", "gate_up", "down"}:
        raise ValueError("unsupported expert precision policy")
    act = layer.act_fn
    caps = (float(act.gate_softcap.softcap), float(act.up_softcap.softcap))
    if min(caps) <= 0:
        raise ValueError("expected positive gate and up softcaps")

    # Keep the actual BF16 Parameters and their checkpoint values. Release GPU
    # storage one projection at a time, after optimizer/device/resume setup.
    def move(p, device):
        p.data = p.detach().to(device)
        # Storage swaps bypass autograd's version counter. Invalidate the
        # Wave-5b replay guard even if a later run reuses an allocator address.
        torch.autograd.graph.increment_version(p)

    if scratches is None:
        scratches = {}

    def convert(p, projection):
        bank = pack_weight(p, shared=True, scratch=scratches.get(projection), block_dx=block_dx)
        if bank.scratch is not None:
            scratches[projection] = bank.scratch
        device = p.device
        move(p, "cpu")
        cleanup.callback(move, p, device)
        return bank

    gate = convert(layer.gate_up_proj, "gate_up") if projections in {"both", "gate_up"} else None
    down = convert(layer.down_proj, "down") if projections in {"both", "down"} else None
    layer._halo_fp8_experts = FrozenExperts(gate, down, caps, layer if projections != "both" else None)
    cleanup.callback(delattr, layer, "_halo_fp8_experts")
