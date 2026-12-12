"""SM90 grouped FP8 projections of sorted Gemma expert tokens, with BF16 outputs."""

import functools
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import _gelu_tanh_terms
from halo.kernels.lowp.quantization import WeightVersionCache

# Bound resident casts to one packed gate/up and one down bank on a rank.
_weight_cache = WeightVersionCache(max_entries=2)
executed_backends: set[str] = set()


@functools.cache
def _deepgemm():
    import deep_gemm  # noqa: PLC0415
    from deep_gemm import utils  # noqa: PLC0415

    utils.set_mk_alignment_for_contiguous_layout(128)
    return deep_gemm


def static_expert_bytes(tokens):
    """Price all padded EP8 assignments, including worst-case skew."""
    # Eight source ranks, eight local assignments per token, up to a tile of padding per expert.
    size = (tokens * 8 * 8 + 16 * 128) * (32 << 10)
    if tokens <= 0:
        raise ValueError("Static DeepEP requires a positive token bound")
    return size


@triton.jit
def _aligned_rows(ends, src, dst, groups, rows, E: tl.constexpr, ALIGN: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    token = tl.full((BLOCK,), -1, tl.int32)
    group = tl.full((BLOCK,), -1, tl.int32)
    padded = 0
    start = 0
    for e in tl.static_range(E):
        stop = tl.load(ends + e)
        valid = (p >= padded) & (p < padded + stop - start)
        token = tl.where(valid, p - padded + start, token)
        group = tl.where(valid, e, group)
        padded += tl.cdiv(stop - start, ALIGN) * ALIGN
        start = stop
    tl.store(src + p, token, mask=p < rows)
    tl.store(groups + p, group, mask=p < rows)
    tl.store(dst + token, p, mask=(p < rows) & (token >= 0))


class ExpertRowLayout(NamedTuple):
    src: torch.Tensor | None
    dst: torch.Tensor | None
    groups: torch.Tensor


def aligned_expert_rows(ends, counts):
    """Pack each expert at DeepGEMM's required M alignment using the dispatch's host counts."""
    alignment = _deepgemm().get_mk_alignment_for_contiguous_layout()
    rows = sum(triton.cdiv(count, alignment) * alignment for count in counts)
    src = ends.new_empty(rows)
    groups = torch.empty_like(src)
    dst = ends.new_empty(sum(counts))
    _aligned_rows[(triton.cdiv(rows, 256),)](ends, src, dst, groups, rows, len(counts), alignment, 256)
    return ExpertRowLayout(src, dst, groups)


@triton.jit
def _quantize_rows(
    x,
    src,
    q,
    scales,
    rows,
    K: tl.constexpr,
    PAD_K: tl.constexpr,
    S_E: tl.constexpr,
    S_N: tl.constexpr,
    S_K: tl.constexpr,
    N: tl.constexpr,
    GATHER: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
    R: tl.constexpr,
    COLUMN_MAJOR: tl.constexpr = False,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    k = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if GATHER:
        rr = tl.load(src + r, mask=r < rows, other=-1)
        addr = rr.to(tl.int64) * S_N
        valid = rr >= 0
    elif N:
        addr = (r // N).to(tl.int64) * S_E + (r % N).to(tl.int64) * S_N
        valid = r < rows
    else:
        addr = r.to(tl.int64) * S_N
        valid = r < rows
    xval = tl.load(x + addr[:, None] + k[None, :] * S_K, mask=valid[:, None] & (k < K)[None, :], other=0.0).to(
        tl.float32
    )
    scale = tl.max(tl.abs(xval), axis=1) / 448.0
    scale = tl.where(scale == 0.0, 1.0, scale)
    qval = tl.clamp(xval / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(q + r[:, None].to(tl.int64) * PAD_K + k[None, :], qval, (r < rows)[:, None] & (k < PAD_K)[None, :])
    if GATHER or COLUMN_MAJOR:
        # Aligned M-major FP32 scales for Hopper TMA; rows is an alignment multiple.
        tl.store(scales + tl.program_id(1) * rows + r, scale, r < rows)
    else:
        tl.store(scales + r * GROUPS + tl.program_id(1), scale, r < rows)


@triton.jit
def _quantize_blocks(
    w,
    q,
    s,
    N: tl.constexpr,
    K: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    S_E: tl.constexpr,
    S_N: tl.constexpr,
    S_K: tl.constexpr,
    B: tl.constexpr,
):
    e = tl.program_id(2).to(tl.int64)
    n = tl.program_id(0) * B + tl.arange(0, B)
    k = tl.program_id(1) * B + tl.arange(0, B)
    v = tl.load(w + e * S_E + n[:, None] * S_N + k[None, :] * S_K, (n < N)[:, None] & (k < K)[None, :], other=0.0).to(
        tl.float32
    )
    scale = tl.max(tl.max(tl.abs(v), axis=1), axis=0) / 448.0
    scale = tl.where(scale == 0.0, 1.0, scale)
    tl.store(q + (e * NP + n[:, None]) * KP + k[None, :], tl.clamp(v / scale, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(s + (e * (NP // B) + tl.program_id(0)) * (KP // B) + tl.program_id(1), scale)


def _row_operand(x, layout=None):
    # x is either [M, K] or the strided NT weight view [E, N, K].
    k = x.shape[-1]
    bank = x.ndim == 3
    if layout is None:
        rows = x.numel() // k
        block = triton.next_power_of_2(k)
        width, groups = k, 1
        scales = x.new_empty(x.shape[:-1], dtype=torch.float32)
        src = x  # unused by the contiguous-row specialization
    else:
        rows, block, groups = layout.groups.numel(), 128, triton.cdiv(k, 128)
        width = groups * block
        scales = torch.empty_strided((rows, groups), (1, rows), dtype=torch.float32, device=x.device)
        src = x if layout.src is None else layout.src
    q = x.new_empty((rows, width), dtype=torch.float8_e4m3fn)
    _quantize_rows[(triton.cdiv(rows, 4), groups)](
        x,
        src,
        q,
        scales,
        rows,
        k,
        width,
        x.stride(0) if bank else 0,
        x.stride(-2),
        x.stride(-1),
        x.shape[-2] if bank else 0,
        layout is not None and layout.src is not None,
        block,
        groups,
        4,
        COLUMN_MAJOR=layout is not None,
    )
    return (q.view(*x.shape) if bank else q), scales


def _block_weight(w):
    e, n, k = w.shape
    gn, gk = triton.cdiv(n, 128), triton.cdiv(k, 128)
    q = w.new_empty((e, gn * 128, gk * 128), dtype=torch.float8_e4m3fn)
    scales = w.new_empty((e, gn, gk), dtype=torch.float32)
    _quantize_blocks[(gn, gk, e)](w, q, scales, n, k, gn * 128, gk * 128, *w.stride(), 128)
    return q, scales


def _weight_operand(weight, dgrad, backend):
    cacheable = isinstance(weight, torch.nn.Parameter) and weight.is_leaf
    key = (weight._version, dgrad, backend)
    cached = _weight_cache.get(weight, key) if cacheable else None
    if cached is None:
        w = weight if dgrad else weight.transpose(1, 2)
        cached = _block_weight(w) if backend == "deepgemm" else _row_operand(w)
        if cacheable:
            _weight_cache.put(weight, key, cached)
    return cached


def expert_fp8_mm(x, weight, ends, layout, backend, *, dgrad=False):
    """Compute x @ W (or x @ W.T for dgrad) for each contiguous expert segment."""
    device = x[0].device if isinstance(x, tuple) else x.device
    if torch.cuda.get_device_capability(device)[0] != 9:
        raise RuntimeError("Gemma expert FP8 requires an SM90 GPU")
    if backend not in ("torch", "deepgemm"):
        raise ValueError(f"Unknown HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND={backend!r}")
    if backend == "deepgemm" and layout.src is None:
        # A capture must contain the cast, even if the parameter's version did
        # not advance when FSDP refilled the unsharded view.
        qweight, sw = _block_weight(weight if dgrad else weight.transpose(1, 2))
    else:
        qweight, sw = _weight_operand(weight, dgrad, backend)
    qx, sx = x if isinstance(x, tuple) else _row_operand(x, layout)
    if backend == "torch":
        out = torch._scaled_grouped_mm(
            qx, qweight.transpose(1, 2), sx, sw, offs=ends, out_dtype=torch.bfloat16, use_fast_accum=False
        )
        executed_backends.add(backend)
        return out
    padded = qx.new_empty((qx.shape[0], qweight.shape[1]), dtype=torch.bfloat16)
    _deepgemm().m_grouped_fp8_gemm_nt_contiguous(
        (qx, sx),
        (qweight, sw),
        padded,
        layout.groups,
        recipe=(1, 128, 128),
        disable_ue8m0_cast=True,
    )
    executed_backends.add(backend)
    logical_n = weight.shape[1] if dgrad else weight.shape[2]
    result = padded[:, :logical_n]
    return result if layout.dst is None else result.index_select(0, layout.dst)


def dispatch_operand(x):
    """Quantize once before rank duplication. DeepEP wants row-major FP32 scales."""
    rows, k = x.shape
    if k % 128 or x.dtype != torch.bfloat16:
        raise ValueError("FP8 dispatch needs BF16 tokens and complete 128-element scale groups")
    groups = k // 128
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn, memory_format=torch.contiguous_format)
    s = x.new_empty((rows, groups), dtype=torch.float32)
    if rows:
        _quantize_rows[(triton.cdiv(rows, 4), groups)](
            x, x, q, s, rows, k, k, 0, *x.stride(), 0, False, 128, groups, 4
        )
    return q, s


@triton.jit
def _pack_received(q, scales, index, expert, out, sm, groups, rows, S0, S1, K: tl.constexpr, R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    block = tl.program_id(1)
    c = block * 128 + tl.arange(0, 128)
    live = tl.load(expert + r) >= 0
    token = tl.load(index + r) // 8
    # Copy the original E4M3 bytes. No second division or rounding at the receiver.
    bits = tl.load(q + token[:, None] * K + c[None, :], mask=live[:, None], other=0)
    scale = tl.load(scales + token * S0 + block * S1, mask=live, other=1.0)
    tl.store(out + r[:, None] * K + c[None, :], bits)
    tl.store(sm + block * rows + r, scale)
    if block == 0:
        # Every nonempty 128-row tile begins with a live assignment. DeepGEMM skips reserve tiles marked -1.
        group = tl.load(expert + r // 128 * 128)
        tl.store(groups + r, group)


def pack_received(received, idx, experts):
    q, scales = received
    rows, k = idx.numel(), q.shape[1]
    if not rows or rows % 128 or k % 128 or not q.is_contiguous() or scales.shape != (q.shape[0], k // 128):
        raise ValueError("Expected aligned Gemma assignments and one scale per 128 features")
    out = q.new_empty((rows, k))
    sm = scales.new_empty((k // 128, rows))
    groups = torch.empty_like(experts, dtype=torch.int32)
    _pack_received[(rows // 4, k // 128)](
        q.view(torch.uint8), scales, idx, experts, out.view(torch.uint8), sm, groups, rows, *scales.stride(), k, 4
    )
    return (out, sm.T), ExpertRowLayout(None, None, groups)


@triton.jit
def _packed_geglu_fp8(
    gu, q, scales, rows, WIDTH: tl.constexpr, PAD: tl.constexpr, R: tl.constexpr, INPLACE: tl.constexpr
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    b = tl.program_id(1)
    c = b * 128 + tl.arange(0, 128)
    addr = r[:, None] * (2 * WIDTH) + c[None, :]
    gate = tl.load(gu + addr, mask=c[None, :] < WIDTH, other=0.0).to(tl.float32)
    up = tl.load(gu + addr + WIDTH, mask=c[None, :] < WIDTH, other=0.0).to(tl.float32)
    gelu, _ = _gelu_tanh_terms(gate)
    act = (gelu * up).to(tl.bfloat16)
    if INPLACE:
        tl.store(gu + addr, act, mask=c[None, :] < WIDTH)
    value = act.to(tl.float32)
    amax = tl.max(tl.abs(value), axis=1)
    scale = tl.where(amax == 0.0, 1.0, amax / 448.0)
    tl.store(q + r[:, None] * PAD + c[None, :], tl.clamp(value / scale[:, None], -448.0, 448.0).to(tl.float8e4nv))
    tl.store(scales + b * rows + r, scale)


def packed_geglu_fp8(gu, *, inplace=False, scratch=None):
    """Read both packed halves once, with zero extension only on the down projection's K axis."""
    rows, double = gu.shape
    width = double // 2
    blocks = triton.cdiv(width, 128)
    if rows % 128 or double % 2 or not gu.is_contiguous():
        raise ValueError("Expected packed gate and up in 128-row expert tiles")
    if scratch is None:
        q = gu.new_empty((rows, blocks * 128), dtype=torch.float8_e4m3fn)
        scales = gu.new_empty((blocks, rows), dtype=torch.float32)
    else:
        # The first no-grad checkpoint pass has finished reading the packed input.
        # Neither view aliases the receive buffers cached for checkpoint replay.
        q_in, scales_in = scratch
        q = q_in.view(-1).narrow(0, 0, rows * blocks * 128).view(rows, blocks * 128)
        scales = scales_in.T.narrow(0, 0, blocks)
    _packed_geglu_fp8[(rows // 4, blocks)](gu, q, scales, rows, width, blocks * 128, 4, inplace)
    return q, scales.T


@triton.jit
def _restore_rows(q, scales, out, rows, K: tl.constexpr, R: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    b = tl.program_id(1)
    c = b * 128 + tl.arange(0, 128)
    addr = r[:, None] * K + c[None, :]
    s = tl.load(scales + b * rows + r)
    tl.store(out + addr, tl.load(q + addr).to(tl.float32) * s[:, None])


def restore_rows(q, scales):
    """Recover BF16 inputs for the gate/up weight gradient during the reverse combine."""
    rows, k = q.shape
    out = torch.empty_like(q, dtype=torch.bfloat16)
    _restore_rows[(rows // 4, k // 128)](q, scales, out, rows, k, 4)
    return out
