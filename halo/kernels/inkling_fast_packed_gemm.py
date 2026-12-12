"""Frozen Inkling-2-Mini projections for Hopper. Prepare each bank once at load time.

Inputs to prepack are in the Wave-4 loader's [expert, output, stored input]
order, after gate/up reordering. Pass its verified FP32 outer factor for NVFP4.
The same 64x64 weight tiles serve all visits, recomputations and adjoints.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@dataclass(frozen=True)
class PackedBank:
    codes: torch.Tensor
    scales: torch.Tensor
    factor: torch.Tensor | None

    @property
    def shape(self):
        e, nt, kt = self.codes.shape[:3]
        return e, nt * 64, kt * 64


def _tiles(a, columns):
    e, n, width = a.shape
    return a.view(torch.uint8).reshape(e, n // 64, 64, width // columns, columns).transpose(2, 3).contiguous()


@torch.no_grad()
def prepack(data, scales, factor=None):
    """Build one direction-independent packed bank on data.device (CPU or GPU).

    Raw uint8 views and release dtypes are both accepted. The factor selects
    NVFP4. Like the release loader, this function accepts Mini's aligned sizes.
    The returned buffers and the factor must stay immutable during use.
    """
    if data.ndim == 2:
        data = data.unsqueeze(0)
        scales = scales.unsqueeze(0)
    if data.ndim != 3 or data.device != scales.device:
        raise ValueError("expected code and scale banks on the same device")
    fp4 = factor is not None
    e, n, stored = data.shape
    k = stored * (2 if fp4 else 1)
    group = 16 if fp4 else 32
    if min(e, n, k) < 1 or n % 64 or k % 64 or scales.shape != (e, n, k // group):
        raise ValueError("expected Mini bank with N,K multiples of 64 and one scale per block")
    if fp4 and (
        factor.dtype != torch.float32 or factor.shape != (e,) or factor.device != data.device or factor.requires_grad
    ):
        raise ValueError("pass one verified frozen float32 outer factor per expert")
    fp8_dtypes = (torch.uint8, torch.float8_e4m3fn)
    scale_dtypes = fp8_dtypes if fp4 else (torch.uint8,)
    if data.dtype not in ((torch.uint8,) if fp4 else fp8_dtypes) or scales.dtype not in scale_dtypes:
        raise ValueError("expected release byte encodings")
    return PackedBank(
        _tiles(data, 32 if fp4 else 64), _tiles(scales, 64 // group), factor.contiguous() if fp4 else None
    )


@triton.jit
def _e2m1(code):
    # Codes 0 and 1 encode zero and 0.5. Normal codes advance by half a BF16 exponent.
    mag = (code & 7).to(tl.uint16)
    bits = tl.where(mag < 2, mag * 0x3F00, (mag + 252) << 6)
    return (bits | ((code.to(tl.uint16) & 8) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _ue8m0(byte):
    # Match the release loader's exp2(byte - 127), including its boundary bytes.
    bits = tl.where(byte == 0, 0x00400000, byte.to(tl.int32) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _weight_tile(Codes, Scales, tile, outer, FP4: tl.constexpr):
    if FP4:
        raw = tl.load(Codes + tile * 2048 + tl.arange(0, 2048))
        raw = tl.reshape(raw, (64, 32))
        w = _e2m1(tl.interleave(raw & 15, raw >> 4)).to(tl.float32)
        byte = tl.load(Scales + tile * 256 + tl.arange(0, 256))
        s = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        block = tl.reshape(w, (256, 16)) * s[:, None]
        return tl.reshape(block * outer, (64, 64)).to(tl.bfloat16)
    else:
        raw = tl.load(Codes + tile * 4096 + tl.arange(0, 4096))
        w = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        s = _ue8m0(tl.load(Scales + tile * 128 + tl.arange(0, 128)))
        return tl.reshape(tl.reshape(w, (128, 32)) * s[:, None], (64, 64)).to(tl.bfloat16)


@triton.jit
def _mx_partial(x, Codes, Scales, tile, half):
    # Each column has a different scale for each 32 terms of the reduction.
    n = tl.arange(0, 64)
    k = tl.arange(0, 32)
    byte = tl.load(Codes + tile * 4096 + n[:, None] * 64 + half * 32 + k[None, :])
    w = byte.to(tl.float8e4nv, bitcast=True)
    exp = tl.load(Scales + tile * 128 + n * 2 + half)
    s = _ue8m0(exp)
    xf = x.to(tl.float8e4nv)
    exact = tl.sum(tl.sum((xf.to(tl.bfloat16) != x).to(tl.int32), 1), 0) == 0
    # Interior exponents preserve the E4M3 significand when scaled to BF16.
    if exact & (tl.min(exp, 0) >= 16) & (tl.max(exp, 0) <= 238):
        partial = tl.dot(xf, tl.trans(w), out_dtype=tl.float32, max_num_imprecise_acc=32)
        result = partial * s[None, :]
    else:
        wb = (w.to(tl.float32) * s[:, None]).to(tl.bfloat16)
        result = tl.dot(x, tl.trans(wb), out_dtype=tl.float32)
    return result


@triton.jit
def _persistent_mm(
    X,
    Ends,
    Codes,
    Scales,
    Factor,
    Y,
    rows,
    sxm,
    sxk,
    E: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BE: tl.constexpr,
    FP4: tl.constexpr,
    DX: tl.constexpr,
    TRY_FP8: tl.constexpr,
    BM: tl.constexpr,
    Weights=None,
    TokenIdx=None,
    InvMap=None,
    Raw=None,
    Ready=None,
    ROUTED: tl.constexpr = False,
    GATE_CAP: tl.constexpr = 1.0,
    UP_CAP: tl.constexpr = 1.0,
):
    red: tl.constexpr = N if DX else K
    width: tl.constexpr = K if DX else N
    nt: tl.constexpr = width // 64
    # Compute the exact prefix sum of nonempty tile counts once per resident CTA.
    ids = tl.arange(0, BE)
    if E == 1:
        starts = tl.full((BE,), 0, tl.int32)
        stops = starts + rows
    else:
        stops = tl.load(Ends + ids, ids < E, other=0)
        starts = tl.load(Ends + ids - 1, (ids > 0) & (ids < E), other=0)
    counts = tl.cdiv(stops - starts, BM)
    prefix = tl.cumsum(counts, 0)
    total = tl.sum(counts, 0) * nt
    for task in range(tl.program_id(0), total, tl.num_programs(0)):
        e = tl.sum(((task >= prefix * nt) & (ids < E)).to(tl.int32), 0)
        select = ids == e
        count = tl.sum(tl.where(select, counts, 0), 0)
        before = tl.sum(tl.where(select, prefix - counts, 0), 0)
        local = task - before * nt
        col = local // count
        m = tl.sum(tl.where(select, starts, 0), 0) + local % count * BM + tl.arange(0, BM)
        end = tl.sum(tl.where(select, stops, 0), 0)
        base = e.to(tl.int64) * (N // 64) * (K // 64)
        outer = 1.0
        if FP4:
            outer = tl.load(Factor + e)
        acc = tl.full((BM, 64), 0, tl.float32)
        for j in range(red // 64):
            tile = base + j * (K // 64) + col if DX else base + col * (K // 64) + j
            xp = X + m[:, None].to(tl.int64) * sxm
            if TRY_FP8:
                for h in tl.static_range(2):
                    kk = j * 64 + h * 32 + tl.arange(0, 32)
                    x = tl.load(xp + kk[None, :] * sxk, m[:, None] < end, 0.0)
                    acc += _mx_partial(x, Codes, Scales, tile, h)
            else:
                kk = j * 64 + tl.arange(0, 64)
                x = tl.load(xp + kk[None, :] * sxk, m[:, None] < end, 0.0)
                if ROUTED:
                    up = tl.load(xp + (kk[None, :] + K) * sxk, m[:, None] < end, 0.0).to(tl.float32)
                    gate = x.to(tl.float32)
                    tg = libdevice.tanh(gate * (1.0 / GATE_CAP))
                    tu = libdevice.tanh(up * (1.0 / UP_CAP))
                    sig = tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
                    x = (((GATE_CAP * tg) * sig) * (UP_CAP * tu)).to(tl.bfloat16)
                w = _weight_tile(Codes, Scales, tile, outer, FP4)
                acc = tl.dot(x, w, acc) if DX else tl.dot(x, tl.trans(w), acc)
        cols = col * 64 + tl.arange(0, 64)
        if ROUTED:
            # Publish the rounded projection before this row increments the
            # completion counter. The eighth producer combines the tile in
            # reference slot order, regardless of the order producers arrived.
            pos = m[:, None].to(tl.int64) * width + cols[None, :]
            tl.store(Raw + pos, acc.to(tl.bfloat16), m[:, None] < end, cache_modifier=".cg")
            token = tl.load(TokenIdx + m, m < end, 0).to(tl.int64)
            tl.debug_barrier()
            previous = tl.atomic_add(Ready + token * nt + col, 1, mask=m < end, sem="acq_rel", scope="gpu")
            last = (m < end) & (previous == 7)
            tl.debug_barrier()
            if tl.sum(last.to(tl.int32), 0) > 0:
                combined = tl.full((BM, 64), 0, tl.float32)
                for k in tl.static_range(8):
                    src = tl.load(InvMap + token * 8 + k, last, 0).to(tl.int64)
                    vals = tl.load(
                        Raw + src[:, None] * width + cols[None, :], last[:, None], 0, cache_modifier=".cg"
                    ).to(tl.float32)
                    wt = tl.load(Weights + src, last, 0).to(tl.float32)
                    combined = tl.fma(vals, wt[:, None], combined)
                tl.store(Y + token[:, None] * width + cols[None, :], combined, last[:, None])
        else:
            tl.store(Y + m[:, None].to(tl.int64) * width + cols[None, :], acc, m[:, None] < end)


def project(x, bank, ends=None, *, dx=False, try_fp8=False, route=None):
    """One projection on expert-sorted BF16 rows. dx selects dY @ W.

    ends is a contiguous int32 vector of nondecreasing cumulative row counts
    ending at x.shape[0], as for torch._grouped_mm. Router owns this invariant.
    Reads activation strides directly, including a broadcast output gradient.
    """
    e, n, k = bank.shape
    reduction_width = n if dx else k
    if route is not None:
        if dx or try_fp8:
            raise ValueError("routed down projection requires a BF16 forward")
        reduction_width = 2 * k
    if x.ndim != 2 or x.shape[1] != reduction_width or x.dtype != torch.bfloat16:
        raise ValueError("expected a 2D BF16 activation with matching reduction width")
    if x.device.type != "cuda" or bank.codes.device != x.device:
        raise ValueError("expected activations and packed bank on one Hopper GPU")
    if ends is None:
        if e != 1:
            raise ValueError("grouped banks require cumulative row counts")
    elif ends.shape != (e,) or ends.dtype != torch.int32 or ends.device != x.device or not ends.is_contiguous():
        raise ValueError("expected one contiguous int32 end per expert")
    with torch.cuda.device(x.device):
        props = torch.cuda.get_device_properties(x.device)
        if props.major != 9:
            raise ValueError("this candidate targets SM90")
        return _project_tiles(x, bank, ends, dx, try_fp8, route, props.multi_processor_count)


def _project_tiles(x, bank, ends, dx, try_fp8, route, sm_count):
    e, n, k = bank.shape
    out = k if dx else n
    rows = x.shape[0]
    kwargs = {}
    if route is None:
        y = x.new_empty((rows, out))
    else:
        weights, token_idx, inv_map, raw, gate_cap, up_cap = route
        if inv_map.shape != (rows // 8, 8) or rows % 8:
            raise ValueError("routed down projection requires eight local slots per token")
        y = x.new_empty((rows // 8, out))
        ready = x.new_zeros((rows // 8, out // 64), dtype=torch.int32)
        kwargs = {
            "Weights": weights,
            "TokenIdx": token_idx,
            "InvMap": inv_map,
            "Raw": raw,
            "Ready": ready,
            "ROUTED": True,
            "GATE_CAP": gate_cap,
            "UP_CAP": up_cap,
        }
    if not rows:
        return y
    bm = 128 if rows >= 256 * e else 64
    # Two persistent blocks per SM give independent decode/load work during MMA waits.
    grid = min(2 * sm_count, (triton.cdiv(rows, bm) + e - 1) * (out // 64))
    fp4 = bank.factor is not None
    # Unused pointer arguments still need a valid device address.
    _persistent_mm[(grid,)](
        x,
        ends if ends is not None else bank.codes,
        bank.codes,
        bank.scales,
        bank.factor if fp4 else bank.codes,
        y,
        rows,
        *x.stride(),
        e,
        n,
        k,
        triton.next_power_of_2(e),
        fp4,
        dx,
        try_fp8 and not fp4 and not dx,
        bm,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
        enable_reflect_ftz=False,
        **kwargs,
    )
    return y


class _FrozenProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank, ends, try_fp8):
        ctx.save_for_backward(bank.codes, bank.scales, bank.factor, ends)
        return project(x, bank, ends, try_fp8=try_fp8)

    @staticmethod
    def backward(ctx, dy):
        codes, scales, factor, ends = ctx.saved_tensors
        return project(dy, PackedBank(codes, scales, factor), ends, dx=True), None, None, None


def grouped_mm(x, bank, ends, *, try_fp8=False):
    """Frozen ragged grouped GEMM with input gradients and no saved activations."""
    return _FrozenProjection.apply(x, bank, ends, try_fp8)


def linear(x, bank, *, try_fp8=False):
    """Bias-free linear projection with arbitrary leading dimensions."""
    if bank.shape[0] != 1 or x.ndim < 1 or x.shape[-1] != bank.shape[2]:
        raise ValueError("linear requires one expert and matching input width")
    flat = x.reshape(-1, x.shape[-1])
    y = grouped_mm(flat, bank, None, try_fp8=try_fp8)
    return y.reshape(*x.shape[:-1], bank.shape[1])
