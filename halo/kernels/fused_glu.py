"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, so the expert path copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.bf16 import round_bf16

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _load_gate_up(
    gate_ptr,
    up_ptr,
    row,
    cols,
    mask,
    stride_gate,
    stride_up,
    width,
    gate_bias,
    up_bias,
    expert_ids,
    row_valid,
    STEP: tl.constexpr,
):
    gate = tl.load(gate_ptr + row * stride_gate + cols * STEP, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + row * stride_up + cols * STEP, mask=mask, other=0).to(tl.float32)
    if gate_bias is not None:
        eid = tl.load(expert_ids + row, mask=row_valid, other=0).to(tl.int64)
        offset = eid * width + cols
        # The stock bias addition stores BF16 before the FP32 activation.
        gate = (gate + tl.load(gate_bias + offset, mask, other=0).to(tl.float32)).to(gate_ptr.dtype.element_ty)
        up = (up + tl.load(up_bias + offset, mask, other=0).to(tl.float32)).to(up_ptr.dtype.element_ty)
    return gate.to(tl.float32), up.to(tl.float32)


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    gate_bias=None,
    up_bias=None,
    expert_ids=None,
    STEP: tl.constexpr = 1,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate, up = _load_gate_up(
            gate_ptr,
            up_ptr,
            row,
            cols,
            mask,
            stride_gate,
            stride_up,
            width,
            gate_bias,
            up_bias,
            expert_ids,
            row < n_rows,
            STEP,
        )
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
    gate_bias=None,
    up_bias=None,
    expert_ids=None,
    STEP: tl.constexpr = 1,
    act_ptr=None,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate, up = _load_gate_up(
            gate_ptr,
            up_ptr,
            row,
            cols,
            mask,
            stride_gate,
            stride_up,
            width,
            gate_bias,
            up_bias,
            expert_ids,
            row < n_rows,
            STEP,
        )
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
            if act_ptr is not None:
                # Emit the BF16 input to the down projection while both clamped operands are in registers.
                tl.store(act_ptr + row * width + cols, activated * up_g, mask=mask)
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine) -> dict:
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
    }


def _glu_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine, *, biases=None) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](
        gate,
        up,
        out,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        **_kernel_args(combine),
        **tile,
        STEP=gate.stride(1),
        **(biases or {}),
    )
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    *,
    biases=None,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine),
        **tile,
        STEP=gate.stride(1),
        **(biases or {}),
    )


@triton.jit(do_not_specialize=["rows"])
def _gptoss_swiglu(
    G,
    U,
    GB,
    UB,
    IDS,
    Y,
    DY,
    DG,
    DU,
    rows,
    alpha,
    limit,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    PACKED: tl.constexpr,
    STEP: tl.constexpr,
    IN_PLACE_G: tl.constexpr = False,
    IN_PLACE_Y: tl.constexpr = False,
):
    # One contiguous tile per program, even across row boundaries. A packed
    # projection owns both halves, whereas two stride-two views need separate gradients.
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    size = (rows + tl.full((), 0, tl.int64)) * WIDTH
    mask = i < size
    if PACKED:
        j = tl.program_id(0).to(tl.int64) * (BLOCK * 2) + tl.arange(0, BLOCK * 2)
        pair = tl.load(G + j, j < 2 * size, other=0)
        gate, up = tl.split(tl.reshape(pair, (BLOCK, 2)))
    else:
        gate = tl.load(G + i * STEP, mask, other=0)
        up = tl.load(U + i * STEP, mask, other=0)
    g = gate.to(tl.float32)
    u = up.to(tl.float32)
    if GB is not None:
        expert = tl.load(IDS + i // WIDTH, mask, other=0).to(tl.int64)
        col = i % WIDTH
        if PACKED:
            boff = expert * (2 * WIDTH) + 2 * col
            bg_v = tl.load(GB + boff, mask, other=0).to(tl.float32)
            bu_v = tl.load(GB + boff + 1, mask, other=0).to(tl.float32)
        else:
            offset = expert * WIDTH + col
            bg_v = tl.load(GB + offset, mask, other=0).to(tl.float32)
            bu_v = tl.load(UB + offset, mask, other=0).to(tl.float32)
        g = round_bf16(g + bg_v).to(tl.float32)
        u = round_bf16(u + bu_v).to(tl.float32)
    a, b, c, sig, _ = _clamped_glu_terms(g, u, alpha, limit, False, True)
    if DY is not None:
        dy = tl.load(DY + i, mask, other=0).to(tl.float32)
    # Backward can also reconstruct the input for the down-projection weight gradient.
    if IN_PLACE_Y:
        tl.store(DY + i, round_bf16(a * b), mask)
    elif Y is not None:
        tl.store(Y + i, round_bf16(a * b), mask)
    if DY is not None:
        dg = round_bf16(tl.where(g <= limit, dy * b * (sig + c * alpha * sig * (1.0 - sig)), 0.0))
        du = round_bf16(tl.where((u >= -limit) & (u <= limit), dy * a, 0.0))
        if PACKED:
            pair_grad = tl.reshape(tl.join(dg, du), (BLOCK * 2,))
            if IN_PLACE_G:
                tl.store(G + j, pair_grad, j < 2 * size)
            else:
                tl.store(DG + j, pair_grad, j < 2 * size)
        else:
            if IN_PLACE_G:
                tl.store(G + i, dg, mask)
                tl.store(U + i, du, mask)
            else:
                tl.store(DG + i, dg, mask)
                tl.store(DU + i, du, mask)


def _shares_storage(tensor: torch.Tensor, *others: torch.Tensor | None) -> bool:
    ptr = tensor.untyped_storage().data_ptr()
    if ptr == 0:
        return False
    return any(other is not None and other.untyped_storage().data_ptr() == ptr for other in others)


def _gptoss_launch(gate, up, combine, biases=(None, None, None), grad=None, *, activation=None, inplace=False):
    packed = up is None
    rows, width = gate.shape
    if packed:
        width //= 2
    bg, bu, ids = biases
    if grad is None:
        y = gate.new_empty((rows, width))
        dg = du = grad_arg = None
        in_place_g = in_place_y = False
    else:
        grad_arg = grad.contiguous()
        in_place_y = bool(
            activation is grad
            and grad.is_contiguous()
            and grad.dtype == gate.dtype
            and grad.shape == (rows, width)
            and not _shares_storage(grad, gate, up, bg, bu, ids)
        )
        if activation is grad and not in_place_y:
            raise ValueError("Cannot overwrite grad in place when it is non-contiguous, mismatched or aliased")
        y = None if in_place_y else activation
        in_place_g = bool(
            inplace
            and gate.is_contiguous()
            and not _shares_storage(gate, grad_arg, y, bg, bu, ids)
            and (packed or (up.is_contiguous() and not _shares_storage(up, gate, grad_arg, y, bg, bu, ids)))
        )
        dg = None if in_place_g else gate.new_empty(gate.shape)
        du = None if (packed or in_place_g) else gate.new_empty(up.shape)
    block = 1024
    # Use the same Triton sigmoid and gradient rounding during replay.
    if rows and width:
        _gptoss_swiglu[(triton.cdiv(rows * width, block),)](
            gate,
            up,
            bg,
            bu,
            ids,
            y,
            grad_arg,
            dg,
            du,
            rows,
            combine.alpha,
            combine.limit,
            width,
            block,
            packed,
            gate.stride(1),
            IN_PLACE_G=in_place_g,
            IN_PLACE_Y=in_place_y,
        )
    if grad is None:
        return y
    return (gate if in_place_g else dg, None if packed else (up if in_place_g else du))


class _InterleavedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projection, combine):
        pair = _as_rows(projection).contiguous()
        ctx.save_for_backward(pair)
        ctx.combine, ctx.shape = combine, projection.shape
        return _gptoss_launch(pair, None, combine).view(*projection.shape[:-1], projection.size(-1) // 2)

    @staticmethod
    def backward(ctx, grad):
        (pair,) = ctx.saved_tensors
        dpair, _ = _gptoss_launch(pair, None, ctx.combine, grad=grad)
        return dpair.view(ctx.shape), None


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        if gate.shape != up.shape or gate.device != up.device:
            raise ValueError("Expected matching gate and up shapes on one device")
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        ctx.flat = (
            combine.up_plus_one
            and gate.dtype == up.dtype == torch.bfloat16
            and gate2d.is_contiguous()
            and up2d.is_contiguous()
        )
        if ctx.flat:
            return _gptoss_launch(gate2d, up2d, combine).view(shape)
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        if ctx.flat:
            dg, du = _gptoss_launch(gate, up, ctx.combine, grad=grad_out)
            return dg.view(ctx.shape), du.view(ctx.shape), None
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class ExpertBiasedGLU(torch.autograd.Function):
    """Gather both expert biases inside the GPT-OSS activation. Supports separate (gate, up) and packed interleaved [gate, up]."""

    @staticmethod
    def forward(ctx, gate, up, gate_bias, up_bias, expert_ids, combine):
        packed = up is None
        if packed:
            if (
                up_bias is not None
                or gate.size(1) % 2
                or gate_bias.size(1) != gate.size(1)
                or expert_ids.shape != (gate.size(0),)
                or not combine.up_plus_one
                or any(t.dtype != torch.bfloat16 for t in (gate, gate_bias))
                or any(not t.is_contiguous() for t in (gate, gate_bias, expert_ids))
            ):
                raise ValueError("Expected contiguous BF16 interleaved GPT-OSS projection, bias bank and expert IDs")
        elif (
            gate.shape != up.shape
            or gate_bias.shape != up_bias.shape
            or gate_bias.size(1) != gate.size(1)
            or expert_ids.shape != (gate.size(0),)
            or not combine.up_plus_one
            or any(t.dtype != torch.bfloat16 for t in (gate, up, gate_bias, up_bias))
            or any(not t.is_contiguous() for t in (gate_bias, up_bias, expert_ids))
        ):
            raise ValueError("Expected BF16 GPT-OSS projections, dense bias banks and one expert ID per row")
        ctx.save_for_backward(gate, up, gate_bias, up_bias, expert_ids)
        ctx.combine = combine
        if not packed and (
            gate.stride() != up.stride()
            or gate.stride(1) not in (1, 2)
            or gate.stride(0) != gate.size(1) * gate.stride(1)
        ):
            raise ValueError("ExpertBiasedGLU needs matching dense or interleaved gate and up projections")
        return _gptoss_launch(gate, up, combine, (gate_bias, up_bias, expert_ids))

    @staticmethod
    def backward(ctx, grad_out):
        gate, up, gate_bias, up_bias, ids = ctx.saved_tensors
        dg, du = _gptoss_launch(gate, up, ctx.combine, (gate_bias, up_bias, ids), grad_out)
        dbg = dbu = None
        if ctx.needs_input_grad[2] or (up_bias is not None and ctx.needs_input_grad[3]):
            hot = (torch.arange(gate_bias.size(0), device=ids.device)[:, None] == ids).to(dg.dtype)
            if ctx.needs_input_grad[2]:
                dbg = hot @ dg
            if up_bias is not None and ctx.needs_input_grad[3]:
                dbu = hot @ du
        return dg, du, dbg, dbu, None, None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def interleaved(self, gate_up: torch.Tensor) -> torch.Tensor:
        """GPT-OSS projection with adjacent gate and up values in each pair."""
        if gate_up.size(-1) % 2:
            raise ValueError("Expected an even interleaved projection width")
        if self.up_plus_one and gate_up.is_cuda and gate_up.dtype == torch.bfloat16 and fused_glu_enabled():
            return _InterleavedSwiGLU.apply(gate_up, self)
        return self(gate_up[..., ::2], gate_up[..., 1::2])

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
