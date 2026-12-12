"""Hopper M-grouped DeepGEMM with FP32 scales. Torch row scaling is an explicit alternate backend."""

import logging
import weakref
from functools import lru_cache

import torch
import triton
import triton.language as tl

from halo.env import env_non_negative_int, nemotron_fp8_backend, nemotron_fp8_dispatch_enabled, nemotron_fp8_enabled
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_route_sort import aligned_plan

logger = logging.getLogger(__name__)
_cache = {}
executions = 0


@lru_cache(maxsize=1)
def _deepgemm():
    import deep_gemm as dg  # noqa: PLC0415

    # SM90 consumes FP32 scale factors. Packed UE8M0 is a Blackwell format.
    return dg


def supported(x, w, ends):
    return (
        x.is_cuda
        and x.device == w.device == ends.device
        and x.dtype == w.dtype == torch.bfloat16
        and x.ndim == 2
        and w.ndim == 3
        and x.shape[0] > 0
        and x.shape[1] == w.shape[1]
        and ends.dtype == torch.int32
        and ends.shape == (w.shape[0],)
        and torch.cuda.get_device_capability(x.device) == (9, 0)
    )


def row_layout(ends, tokens, alignment):
    counts = ends.diff(prepend=ends.new_zeros(1))
    padded = (counts + alignment - 1) // alignment * alignment
    padded_ends = padded.cumsum(0)
    # A static upper bound avoids copying a scalar per GEMM to the host.
    rows = triton.cdiv(tokens, alignment) * alignment + (len(ends) - 1) * alignment
    pos = torch.arange(rows, device=ends.device, dtype=torch.int32)
    bank = torch.searchsorted(padded_ends, pos, right=True).clamp_max(len(ends) - 1)
    shift = padded_ends - padded - (ends - counts)
    source = pos - shift[bank]
    valid = (pos < padded_ends[-1]) & (source < ends[bank])
    src = torch.where(valid, source, -1).int()
    groups = torch.where(valid, bank, -1).int()
    token = torch.arange(tokens, device=ends.device)
    dst = token + shift[torch.searchsorted(ends, token, right=True)]
    return src, groups, dst


@triton.jit
def _pack_rows(
    X,
    Src,
    Q,
    Scale,
    K: tl.constexpr,
    KP: tl.constexpr,
    SX: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    BLOCK: tl.constexpr,
    RELU2: tl.constexpr = False,
):
    row, block = tl.program_id(0), tl.program_id(1)
    src = row if Src is None else tl.load(Src + row)
    k = block * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + src.to(tl.int64) * SX + k, (src >= 0) & (k < K), 0).to(tl.float32)
    if RELU2:
        r = tl.maximum(x, 0.0)
        # Keep the down projection's BF16 rounding point without writing an activation matrix.
        x = (r * r).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1.0e-12)
    data = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(Q + row.to(tl.int64) * KP + k, data)
    # Expert loads vary per batch. Derive the column stride on device so a
    # new aligned row count never triggers compilation inside a collective.
    column_stride = tl.num_programs(0) if SS1 is None else SS1
    tl.store(Scale + row * SS0 + block * column_stride, scale)


@triton.jit
def _pack_weight(
    W,
    Q,
    Scale,
    QT,
    ScaleT,
    K: tl.constexpr,
    N: tl.constexpr,
    KP: tl.constexpr,
    NP: tl.constexpr,
    SE: tl.constexpr,
    SK: tl.constexpr,
    SN: tl.constexpr,
):
    kb, nb, e = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    k = kb * 128 + tl.arange(0, 128)
    n = nb * 128 + tl.arange(0, 128)
    x = tl.load(
        W + e.to(tl.int64) * SE + n[:, None] * SN + k[None, :] * SK, (n[:, None] < N) & (k[None, :] < K), 0
    ).to(tl.float32)
    # A single reduction avoids spilling the intermediate row maxima
    # when the weight is transposed for the input gradient.
    scale = tl.maximum(tl.max(tl.abs(x)) / 448.0, 1.0e-12)
    data = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv, fp_downcast_rounding="rtne")
    tl.store(Q + (e.to(tl.int64) * NP + n[:, None]) * KP + k[None, :], data)
    tl.store(Scale + (e * (NP // 128) + nb) * (KP // 128) + kb, scale)
    # Transposing a square tile leaves its absolute maximum unchanged.
    if QT is not None:
        tl.store(QT + (e.to(tl.int64) * KP + k[:, None]) * NP + n[None, :], tl.trans(data))
        tl.store(ScaleT + (e * (KP // 128) + kb) * (NP // 128) + nb, scale)


def weight_cache_bytes():
    """Resident packed matrices and scale factors, excluding temporary projection operands."""
    return sum(t.nbytes for _, _, pair in _cache.values() for t in pair)


def weight_cache_limit():
    return env_non_negative_int("HALO_NEMOTRON_FP8_CACHE_MIB", 2048) << 20


def _weight_operand(w, transpose, backend, cacheable=True):
    # Only resident EP parameters have stable version counters. FSDP unsharded views can pin _version.
    eligible = (
        cacheable
        and isinstance(w, torch.nn.Parameter)
        and w.is_leaf
        and not getattr(w, "_is_fsdp_managed_module", False)
    )
    key = id(w), transpose, backend
    stamp = (w._version, w.data_ptr(), w.device, w.shape, w.stride())
    entry = _cache.get(key) if eligible else None
    if entry and entry[0]() is w and entry[1] == stamp:
        return entry[2]
    reverse_key = id(w), not transpose, backend
    if eligible:
        for slot in (key, reverse_key):
            old = _cache.get(slot)
            if old and (old[0]() is not w or old[1] != stamp):
                _cache.pop(slot)
        free = weight_cache_limit() - weight_cache_bytes()
    mat = w.transpose(1, 2) if transpose else w
    e, k, n = mat.shape
    reverse = None
    if backend == "torch":
        # _scaled_grouped_mm's Hopper ABI uses one scale per row/column, not 128x128 scales.
        wt = mat.transpose(1, 2).contiguous()
        sf = wt.abs().amax(-1).float().clamp_min(1.0e-9) / 448.0
        operand = ((wt / sf.unsqueeze(-1)).to(torch.float8_e4m3fn), sf)
    else:
        kp, npad = triton.cdiv(k, 128) * 128, triton.cdiv(n, 128) * 128
        data = w.new_empty((e, npad, kp), dtype=torch.float8_e4m3fn)
        sf = w.new_empty((e, npad // 128, kp // 128), dtype=torch.float32)
        data_t = sf_t = None
        # Never allocate a speculative transpose beyond the persistent cache budget.
        if eligible and not transpose and w.requires_grad and 2 * (data.nbytes + sf.nbytes) <= free:
            data_t = data.new_empty((e, kp, npad))
            sf_t = sf.new_empty((e, kp // 128, npad // 128))
            reverse = data_t, sf_t
        _pack_weight[(kp // 128, npad // 128, e)](
            mat, data, sf, data_t, sf_t, k, n, kp, npad, *mat.stride(), num_warps=16
        )
        operand = data, sf
    if eligible and sum(t.nbytes for t in operand) <= free:

        def expired(ref):
            for slot in (key, reverse_key):
                if _cache.get(slot, (None,))[0] is ref:
                    _cache.pop(slot)

        ref = weakref.ref(w, expired)
        _cache[key] = ref, stamp, operand
        if reverse is not None:
            _cache[reverse_key] = ref, stamp, reverse
    return operand


def clear_weight_cache():
    _cache.clear()


def pack_dispatch(x, width):
    """Quantize once per source token, before DeepEP replicates it across ranks."""
    if x.ndim != 2 or x.shape[1] % 128 or width % 128 or width < x.shape[1]:
        raise ValueError("Expected complete FP8 scale blocks")
    x = x.contiguous()
    data = x.new_empty((len(x), width), dtype=torch.float8_e4m3fn)
    scales = x.new_empty((len(x), width // 128), dtype=torch.float32)
    if len(x):
        _pack_rows[(len(x), width // 128)](
            x, None, data, scales, x.shape[1], width, x.stride(0), *scales.stride(), 128
        )
    return data, scales


@triton.jit
def _gather_fp8(X, Scale, Index, Out, OutScale, K: tl.constexpr, SX: tl.constexpr, SS: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    src = tl.load(Index + row).to(tl.int64)
    k = block * 128 + tl.arange(0, 128)
    x = tl.load(X + src * SX + k)
    scale = tl.load(Scale + src * SS + block)
    tl.store(Out + row.to(tl.int64) * K + k, x)
    tl.store(OutScale + block * tl.num_programs(0) + row, scale)


def gather_fp8(packet, indices):
    data, scales = packet
    n, k = indices.numel(), data.shape[1]
    if data.stride(1) != 1 or scales.stride(1) != 1 or scales.shape != (len(data), k // 128):
        raise ValueError("Unexpected DeepEP FP8 scale layout")
    out = data.new_empty((n, k))
    sf = scales.new_empty((k // 128, n)).T
    if n:
        _gather_fp8[(n, k // 128)](data, scales, indices, out, sf, k, data.stride(0), scales.stride(0))
    return out, sf


def aligned_projection(x, weight, groups, cacheable, transpose=False, *, relu2=False):
    """M-aligned rows stay in the same layout for all four expert GEMMs."""
    if not nemotron_fp8_dispatch_enabled():
        raise RuntimeError("Aligned projections require opt-in FP8 dispatch")
    dg = _deepgemm()
    if 128 % dg.get_m_alignment_for_contiguous_layout():
        raise RuntimeError("DeepGEMM requires a different expert alignment")
    b, sb = _weight_operand(weight, transpose, "deep_gemm", cacheable)
    n, kp = groups.numel(), b.shape[2]
    if isinstance(x, tuple):
        a, sa = x
    else:
        if x.stride(1) != 1:
            x = x.contiguous()
        a = x.new_empty((n, kp), dtype=torch.float8_e4m3fn)
        sa = x.new_empty((kp // 128, n), dtype=torch.float32).T
        _pack_rows[(n, kp // 128)](x, None, a, sa, x.shape[1], kp, x.stride(0), 1, None, 128, relu2)
    out = weight.new_empty((n, b.shape[1]))
    dg.m_grouped_fp8_gemm_nt_contiguous((a, sa), (b, sb), out, groups, recipe=(1, 128, 128))
    # The activation and dW kernels accept the padded leading stride.
    return out[:, : weight.shape[1 if transpose else 2]]


def projection(x, weight, ends, transpose=False, cacheable=True):
    global executions
    if not nemotron_fp8_enabled():
        raise RuntimeError("FP8 projection requires HALO_NEMOTRON_FP8=1")
    backend = nemotron_fp8_backend()
    if backend not in ("deep_gemm", "torch"):
        raise ValueError(f"Unknown Nemotron FP8 backend {backend}")
    b, sb = _weight_operand(weight, transpose, backend, cacheable)
    if backend == "torch":
        sa = x.abs().amax(1).float().clamp_min(1.0e-9) / 448.0
        a = (x / sa[:, None]).to(torch.float8_e4m3fn).contiguous()
        out = torch._scaled_grouped_mm(
            a, b.transpose(1, 2), sa, sb, offs=ends, out_dtype=torch.bfloat16, use_fast_accum=False
        )
    else:
        dg = _deepgemm()
        align = dg.get_m_alignment_for_contiguous_layout()
        src, groups, dst = row_layout(ends, x.shape[0], align)
        rows, kp = src.numel(), b.shape[-1]
        a = x.new_empty((rows, kp), dtype=torch.float8_e4m3fn)
        # TMA loads scales along the M dimension in multiples of four FP32 values.
        sa = torch.empty_strided(
            (rows, kp // 128), (1, triton.cdiv(rows, 4) * 4), device=x.device, dtype=torch.float32
        )
        x = x.contiguous()
        _pack_rows[(rows, kp // 128)](x, src, a, sa, x.shape[1], kp, x.stride(0), *sa.stride(), 128)
        padded = x.new_empty((rows, b.shape[1]))
        dg.m_grouped_fp8_gemm_nt_contiguous((a, sa), (b, sb), padded, groups, recipe=(1, 128, 128))
        n = weight.shape[1 if transpose else 2]
        out = padded[:, :n].index_select(0, dst)
    executions += 1
    if executions == 1:
        logger.info("Nemotron FP8 GEMM executed backend=%s", backend)
    return out


class ExpertFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, ends, cacheable):
        ctx.cacheable = cacheable
        ctx.save_for_backward(x, weight, ends)
        return projection(x, weight, ends, cacheable=cacheable)

    @staticmethod
    def backward(ctx, grad):
        x, w, ends = ctx.saved_tensors
        grad = grad.to(x.dtype).contiguous()
        dx = projection(grad, w, ends, True, ctx.cacheable) if ctx.needs_input_grad[0] else None
        _, dw = grouped_mm_grads(x, w, grad, ends, False, ctx.needs_input_grad[1])
        return dx, dw, None, None


@torch.no_grad()
def warm_dispatch(up, down, top_k, cacheable, width):
    """Compile padded sort, gather and both GEMM directions before entering the collective."""
    token = up.new_zeros(1, up.shape[1])
    data, sf = pack_dispatch(token, width)
    packet = data[:, : token.size(1)], sf[:, : token.size(1) // 128]
    experts = torch.full((1, top_k), -1, device=up.device, dtype=torch.long)
    experts[0, 0] = 0
    plan = aligned_plan(experts, (128,) + (0,) * (up.shape[0] - 1))
    operand = gather_fp8(packet, plan.token_indices)
    y = aligned_projection(operand, up, plan.expert_ids, cacheable)
    y = aligned_projection(y, down, plan.expert_ids, cacheable, relu2=True)
    y = aligned_projection(y, down, plan.expert_ids, cacheable, True)
    aligned_projection(y.contiguous(), up, plan.expert_ids, cacheable, True)
