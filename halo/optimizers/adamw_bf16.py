"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step advances ``_version`` itself, as its Triton stores
are invisible to ATen and every reader of the counter, autograd's check on saved tensors among them, must see each
write."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.distributed.tensor import DTensor

from halo.env import env_flag
from halo.kernels.cuda_nvrtc.adam import name_hashes, resolve_scale, try_step
from halo.kernels.expert_shadow import finish_shadow_update, register_expert_shadow, shadow_for_update
from halo.models.introspection.loops import module_calls
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    _SR_SEED_MASK,
    SR_BLOCK_SIZE,
    _splitmix64,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.host_read import HostRead
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# Hopper (H100/H200) and Blackwell (B200/B300), where the multi-tensor launch is measured and PTX-verified.
# Elsewhere each launch steps one tensor at TABLE_SIZE 1, which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(9, 0), (10, 0), (10, 3), (12, 0)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_FP32: tl.constexpr = False,
    STREAM_FP32: tl.constexpr = False,
    WRITE_SHADOW: tl.constexpr = False,
):
    """Fused Adam step for a group of bf16 (stochastic-rounded) or fp32 params.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype (or fp32
    when ``IS_FP32``). The divisibility flags restore what the table loads hide from the compiler: the per-element
    code, each element's FMA association included, depends on them, so a tensor matches its lone launch bit for bit
    only under its own flags. ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    if WRITE_SHADOW:
        # FP32 weights have no rounding seed. Its table slot holds the destination address.
        tl.static_assert(IS_FP32)
        shadow = tl.load(index_table + _ROW_SEED * num_tensors + tensor).to(tl.pointer_type(tl.bfloat16))
    if not IS_FP32:
        seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    # On Hopper these FP32 banks are streamed once and exceed L2. Keep the
    # lookup and coefficient tables cacheable in L1.
    modifier: tl.constexpr = ".cg" if STREAM_FP32 else ""
    for block in range(first_block, end_block):
        if IS_FP32:
            offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        else:
            lane = tl.arange(0, QUARTER)
            offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask, cache_modifier=modifier).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask, cache_modifier=modifier)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            if IS_FP32:
                scale = tl.load(grad_scale_ptr).to(tl.float32)
                grad = grad * scale
            else:
                scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
                grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask, cache_modifier=modifier).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask, cache_modifier=modifier).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        if IS_FP32:
            tl.store(ea_base + ea_off + offsets, ea, mask=mask)
            tl.store(easq_base + easq_off + offsets, easq, mask=mask)
            p = p * wd_factor
            denom = tl.math.sqrt(easq) / bc2_sqrt + eps
            p = p - step_size * ea / denom
            tl.store(p_base + p_off + offsets, p, mask=mask)
            if WRITE_SHADOW:
                tl.store(shadow + offsets, p.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)
        else:
            # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
            tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

            r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
            bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
            easq_noise = (bits >> 16).to(tl.int32)
            rand_noise = (bits & 0xFFFF).to(tl.int32)

            # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
            tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

            # The weight update reads the un-rounded second moment.
            p = p * wd_factor
            denom = tl.math.sqrt(easq) / bc2_sqrt + eps
            p = p - step_size * ea / denom
            tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, Tensor, Tensor, Tensor]  # local p, grad, exp_avg, exp_avg_sq
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, bool, bool, bool, bool]  # _divisibility(tensors)

    shadow: Tensor | None = None

    @property
    def seed_or_shadow(self) -> int:
        return self.seed if self.shadow is None else self.shadow.data_ptr()

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible, self.shadow is not None)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, bool, bool, bool, bool]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    return dict(zip(_DIVISIBILITY_FLAGS, distinct.pop(), strict=True))


def _fused_update(
    p: Tensor,
    name: str,
    state: dict,
    group: dict,
    param_index: int | None = None,
    hparams: tuple[float, float, float, float, float, float, float, float] | None = None,
) -> _FusedUpdate:
    tensors = (to_local(p), to_local(p.grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"]))
    step = state["step"]
    # The kernel derives both noise streams from the first seed.
    idx = sr_param_index(name) if param_index is None else param_index
    seed = sr_seed_pair(_SR_KEY, step, idx)[0]
    if hparams is None:
        beta1, beta2 = group["betas"]
        hparams = (*_step_hparams(group, step), 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors), shadow_for_update(p))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in _ROLE_ROWS]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed_or_shadow)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _stream_fp32(device, fp32):
    return (
        fp32 and device.type == "cuda" and torch.cuda.get_device_capability(device) == (9, 0)
        and env_flag("HALO_OPT_ADAMW_STREAM_FP32", True)
    )


def _adam_launch_shape(wide):
    # Keep the index table's 16,384 elements per CTA. FP32 has no Philox lane numbering.
    if wide:
        return {"BLOCK_SIZE": 2 * SR_BLOCK_SIZE, "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM // 2,
                    "num_warps": _ADAM_NUM_WARPS, "maxnreg": 64}
    return {"BLOCK_SIZE": SR_BLOCK_SIZE, "BLOCKS_PER_PROGRAM": _BLOCKS_PER_PROGRAM,
                "num_warps": _ADAM_NUM_WARPS, "maxnreg": _ADAM_MAX_REGISTERS}


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    p, grad, exp_avg, exp_avg_sq = updates[0].tensors
    _adam_bf16_sr_kernel[(num_programs,)](
        p,
        grad,
        exp_avg,
        exp_avg_sq,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        WRITE_SHADOW=updates[0].shadow is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        IS_FP32=p.dtype == torch.float32,
        STREAM_FP32=_stream_fp32(p.device, p.dtype == torch.float32),
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fill_pinned_tables(updates: Sequence[_FusedUpdate], idx_pin: Tensor, hp_pin: Tensor) -> int:
    """Populate pre-allocated pinned staging buffers directly without intermediate Python-list tensors."""
    n_upd = len(updates)
    t0 = updates[0].tensors
    b0, b1, b2, b3 = t0[0].data_ptr(), t0[1].data_ptr(), t0[2].data_ptr(), t0[3].data_ptr()
    s0, s1, s2, s3 = t0[0].element_size(), t0[1].element_size(), t0[2].element_size(), t0[3].element_size()
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    idx_np = idx_pin.numpy()
    hp_np = hp_pin.numpy()
    num_programs = 0
    first_hp = updates[0].hparams
    uniform_hp = True
    for i, update in enumerate(updates):
        p_t, g_t, ea_t, easq_t = update.tensors
        n = p_t.numel()
        o0 = p_t.data_ptr() - b0
        o1 = g_t.data_ptr() - b1
        o2 = ea_t.data_ptr() - b2
        o3 = easq_t.data_ptr() - b3
        if (
            g_t.numel() != n
            or ea_t.numel() != n
            or easq_t.numel() != n
            or not (p_t.is_contiguous() and g_t.is_contiguous() and ea_t.is_contiguous() and easq_t.is_contiguous())
            or o0 % s0
            or o1 % s1
            or o2 % s2
            or o3 % s3
        ):
            raise ValueError(
                f"AdamWBF16 steps contiguous, element-aligned local shards: got {tuple(p_t.shape)} beside a "
                f"{n}-element parameter"
            )
        idx_np[0, i] = num_programs
        idx_np[1, i] = n
        idx_np[2, i] = update.seed_or_shadow
        idx_np[3, i] = o0 // s0
        idx_np[4, i] = o1 // s1
        idx_np[5, i] = o2 // s2
        idx_np[6, i] = o3 // s3
        if uniform_hp and update.hparams != first_hp:
            uniform_hp = False
        num_programs += (n + per_program - 1) // per_program
    if uniform_hp:
        for r, val in enumerate(first_hp):
            hp_np[r, :n_upd] = val
    else:
        for i, update in enumerate(updates):
            hp_np[:, i] = update.hparams
    return num_programs


class _AdamChunkPlan(NamedTuple):
    """Static layout for one fused multi-tensor AdamWBF16 launch chunk."""

    is_expert: bool
    is_fp32: bool
    grad_dtype: torch.dtype
    device: torch.device
    table_size: int
    num_programs: int
    spec_kwargs: dict[str, bool]
    grad_aligned: bool
    p_base: Tensor
    ea_base: Tensor
    easq_base: Tensor
    params: tuple[Tensor, ...]
    p_locals: tuple[Tensor, ...]
    ea_locals: tuple[Tensor, ...]
    easq_locals: tuple[Tensor, ...]
    p_ptrs: tuple[int, ...]
    ea_ptrs: tuple[int, ...]
    easq_ptrs: tuple[int, ...]
    numels: tuple[int, ...]
    sr_indices: tuple[int, ...]
    group_indices: tuple[int, ...]
    uniform_group_idx: int | None
    shadows: tuple[Tensor | None, ...]
    idx_template: Tensor  # [7, nt] int64 with rows 0, 1, 3, 5, 6 populated


class _AdamStaticPlan(NamedTuple):
    """Cached launch plan across steps when parameter topology and grad presence stay constant."""

    group_param_ids: tuple[tuple[int, ...], ...]
    expert_ids_ref: set[int] | None
    has_expert_div: bool
    chunks: tuple[_AdamChunkPlan, ...]
    fused_params: tuple[Tensor, ...]
    no_grad_params: tuple[Tensor, ...]
    all_params: tuple[Tensor, ...]


def _build_chunk_plan(is_expert: bool, updates: Sequence[_FusedUpdate], group_indices: Sequence[int], sr_indices: Sequence[int]) -> _AdamChunkPlan:
    device = updates[0].tensors[0].device
    t0 = updates[0].tensors
    b0, b2, b3 = t0[0].data_ptr(), t0[2].data_ptr(), t0[3].data_ptr()
    s0, s2, s3 = t0[0].element_size(), t0[2].element_size(), t0[3].element_size()
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    nt = len(updates)
    idx_template = torch.zeros((_INDEX_ROWS, nt), dtype=torch.int64)
    first_progs: list[int] = []
    numels: list[int] = []
    p_offs: list[int] = []
    ea_offs: list[int] = []
    easq_offs: list[int] = []
    num_programs = 0
    for u in updates:
        p_t, _g_t, ea_t, easq_t = u.tensors
        n = p_t.numel()
        first_progs.append(num_programs)
        numels.append(n)
        p_offs.append((p_t.data_ptr() - b0) // s0)
        ea_offs.append((ea_t.data_ptr() - b2) // s2)
        easq_offs.append((easq_t.data_ptr() - b3) // s3)
        num_programs += (n + per_program - 1) // per_program
    idx_template[0] = torch.tensor(first_progs, dtype=torch.int64)
    idx_template[1] = torch.tensor(numels, dtype=torch.int64)
    if updates[0].shadow is not None:
        idx_template[2] = torch.tensor([u.seed_or_shadow for u in updates], dtype=torch.int64)
    idx_template[3] = torch.tensor(p_offs, dtype=torch.int64)
    idx_template[5] = torch.tensor(ea_offs, dtype=torch.int64)
    idx_template[6] = torch.tensor(easq_offs, dtype=torch.int64)
    spec = _specialization(u.divisible for u in updates)
    g0 = group_indices[0]
    uniform_g = g0 if all(g == g0 for g in group_indices) else None
    return _AdamChunkPlan(
        is_expert=is_expert,
        is_fp32=t0[0].dtype == torch.float32,
        grad_dtype=t0[1].dtype,
        device=device,
        table_size=_tensors_per_launch(device),
        num_programs=num_programs,
        spec_kwargs=spec,
        grad_aligned=spec["GRAD_ALIGNED"],
        p_base=t0[0],
        ea_base=t0[2],
        easq_base=t0[3],
        params=tuple(u.param for u in updates),
        p_locals=tuple(u.tensors[0] for u in updates),
        ea_locals=tuple(u.tensors[2] for u in updates),
        easq_locals=tuple(u.tensors[3] for u in updates),
        p_ptrs=tuple(u.tensors[0].data_ptr() for u in updates),
        ea_ptrs=tuple(u.tensors[2].data_ptr() for u in updates),
        easq_ptrs=tuple(u.tensors[3].data_ptr() for u in updates),
        numels=tuple(numels),
        sr_indices=tuple(sr_indices),
        group_indices=tuple(group_indices),
        uniform_group_idx=uniform_g,
        idx_template=idx_template,
        shadows=tuple(u.shadow for u in updates),
    )


def _table_views(packed: Tensor, count: int) -> tuple[Tensor, Tensor]:
    # Eight fp32 coefficients occupy 32 bytes per parameter. Putting them first
    # keeps both table pointers 16-byte aligned even for an odd parameter count.
    boundary = 32 * count
    hparams = packed[:boundary].view(torch.float32).view(8, count)
    index = packed[boundary:].view(torch.int64).view(_INDEX_ROWS, count)
    return index, hparams


def _acquire_tables(staging, slot, count):
    stride = 32 + 8 * _INDEX_ROWS
    while len(staging) <= slot:
        packed = torch.empty(stride * _MAX_TENSORS_PER_LAUNCH, dtype=torch.uint8, device="cpu", pin_memory=True)
        staging.append((packed, torch.cuda.Event()))
    packed, done = staging[slot]
    if not done.query():
        # The pinned allocator tracks outstanding nonblocking H2D transfers.
        # Allocate a fresh table instead of draining a queued optimizer step.
        packed = torch.empty_like(packed, pin_memory=True)
        done = torch.cuda.Event()
        staging[slot] = packed, done
    return packed[:stride * count], done


def _upload_tables(packed, done, device, count):
    tables = packed.to(device, non_blocking=True)
    done.record(torch.cuda.current_stream(device))
    return _table_views(tables, count)


def _fused_adam_bf16_step(
    updates: Sequence[_FusedUpdate],
    grad_scale: Tensor | None,
    skip: Tensor | None,
    staging: list[tuple[Tensor, torch.cuda.Event]] | None = None,
    slot: int = 0,
    deferred=None,
) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    device = updates[0].tensors[0].device
    if staging is not None and device.type == "cuda":
        count = len(updates)
        packed, done_ev = _acquire_tables(staging, slot, count)
        idx_view, hp_view = _table_views(packed, count)
        num_programs = _fill_pinned_tables(updates, idx_view, hp_view)
        index_dev, hparams_dev = _upload_tables(packed, done_ev, device, count)
    else:
        index, hparams, num_programs = _launch_tables(updates)
        # A pageable copy would synchronize the stream at the step's head.
        index_dev = index.pin_memory().to(device, non_blocking=True)
        hparams_dev = hparams.pin_memory().to(device, non_blocking=True)
    if deferred is not None:
        window, meta = deferred
        indices, seeds = zip(*meta, strict=True)
        window.select(indices, None if updates[0].tensors[0].dtype == torch.float32 else seeds, index_dev, hparams_dev)
    _launch_fused(updates, index_dev, hparams_dev, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


class AdamStepWindow:
    """Select the applied step on device. Host counters advance speculatively until drain."""

    capacity = 32

    def __init__(self, params, base, device, streak, limit, fresh=()):
        self.params = params
        self.fresh = fresh
        self.base = base
        self.limit = limit
        self.initial_streak = streak
        self.norms = []
        self.streak = torch.full((), streak, dtype=torch.int32, device=device)
        self.stopped = torch.zeros_like(self.streak, dtype=torch.bool)
        self.index = torch.zeros(1, dtype=torch.int64, device=device)
        self.seeds = {}
        self.group_slots = {}

    def stage(self, step, norm):
        self.norms.append((step, norm))
        bad = ~torch.isfinite(norm)
        self.streak = torch.where(bad, self.streak + 1, 0)
        self.stopped.logical_or_(self.streak > self.limit)
        return bad | self.stopped

    def _upload(self, values, dtype):
        tensor = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=self.index.is_cuda)
        return tensor.to(self.index.device, non_blocking=True)

    def prepare(self, groups):
        rows = range(self.base + 1, self.base + len(self.norms) + 1)
        factors = self._upload(
            [[_step_hparams(group, i)[2:4] for group in groups] for i in rows], torch.float32
        )
        self.factors = factors.index_select(0, self.index)[0].T.contiguous()

    def select(self, indices, seeds, index_table, hparams):
        # Select by applied steps, including after consecutive skips. Use the
        # scheduler's current LR for every possible bias correction.
        if all(i == indices[0] for i in indices):
            values = self.factors[:, indices[0], None].expand_as(hparams[2:4])
        else:
            if indices not in self.group_slots:
                self.group_slots[indices] = self._upload(indices, torch.int64)
            values = self.factors.index_select(1, self.group_slots[indices])
        hparams[2:4].copy_(values)
        if seeds is not None:
            if seeds not in self.seeds:
                self.seeds[seeds] = self._upload(
                    [[sr_seed_pair(_SR_KEY, self.base + i + 1, idx)[0] for idx in seeds]
                     for i in range(self.capacity)], torch.int64,
                )
            index_table[2].copy_(self.seeds[seeds].index_select(0, self.index)[0])

    def finish(self, state):
        values = HostRead(torch.stack([norm for _, norm in self.norms])).tolist()
        # Count actual suppressed updates, including any after a fatal streak.
        skipped = 0
        streak = self.initial_streak
        for value in values:
            if streak > self.limit or not math.isfinite(value):
                skipped += 1
                streak += 1
            else:
                streak = 0
        if skipped:
            for p in self.params:
                state[p]["step"] -= skipped
            if skipped == len(values):
                for p in self.fresh:
                    state.pop(p, None)
        return [(step, value) for (step, _), value in zip(self.norms, values, strict=True)]


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """bf16 params take the fused Triton step (eager with ``use_triton=False`` or off CUDA), many per launch on
    sm_90/100/103 and one elsewhere. Contiguous FP32 masters use separate fused launch tables by gradient dtype."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._wide_expert_step = False
        self._grad_scale: Tensor | tuple[Tensor, float] | None = None
        self._cuda_hashes = (
            name_hashes(self.param_groups, sr_param_index)
            if use_triton and env_flag("HALO_OPT_FUSED_ADAMW_FP32", True) and not env_flag("HALO_OPT_HF_EXPERT_SHADOW")
            else None
        )
        self._expert_grad_div: tuple[set[int], int] | None = None
        self._expert_div_scalars: dict[tuple[torch.device, int], Tensor] = {}
        self._sr_param_indices: dict[str, int] = {}
        self._pinned_staging: list[tuple[Tensor, torch.cuda.Event]] = []
        self._static_plan: _AdamStaticPlan | None = None

    _step_window = None

    def begin_step_window(self, norm, streak, limit):
        if not self._use_triton or not env_flag("HALO_OPT_FUSED_ADAMW_FP32", True):
            return None
        params = tuple(p for group in self.param_groups for p in group["params"])
        if not params or any(
            p.device != norm.device or p.dtype not in (torch.float32, torch.bfloat16)
            or not to_local(p).is_contiguous()
            or (p.grad is not None and (not to_local(p.grad).is_contiguous()
                or p.grad.dtype not in (torch.float32, torch.bfloat16)))
            for p in params
        ):
            return None
        steps = {self.state.get(p, {}).get("step", 0) for p in params}
        if len(steps) != 1 or not isinstance(next(iter(steps)), int):
            return None
        fresh = tuple(p for p in params if not self.state.get(p))
        self._step_window = AdamStepWindow(params, steps.pop(), norm.device, streak, limit, fresh)
        return self._step_window

    def _try_run_static_plan(
        self,
        plan: _AdamStaticPlan,
        expert_ids: set[int],
        has_expert_div: bool,
        scale_for,
        skip: Tensor | None,
    ) -> bool:
        """Fast path when parameter topology, state buffers, and bf16 grad presence match the cached plan."""
        if (
            not self._use_triton
            or plan.has_expert_div != has_expert_div
            or (has_expert_div and expert_ids is not plan.expert_ids_ref)
            or len(self.param_groups) != len(plan.group_param_ids)
            or any(
                tuple(id(p) for p in g["params"]) != pids
                for g, pids in zip(self.param_groups, plan.group_param_ids, strict=True)
            )
        ):
            return False
        for p in plan.no_grad_params:
            if p.grad is not None:
                return False

        # Validate every chunk's grads and static tensor addresses before mutating any state["step"].
        chunk_grads: list[tuple[Tensor, list[int]]] = []
        state_map = self.state
        for chunk in plan.chunks:
            grads: list[Tensor] = []
            dev = chunk.device
            aligned = chunk.grad_aligned
            for p, p_ptr, ea_ptr, easq_ptr, n, shadow in zip(
                chunk.params, chunk.p_ptrs, chunk.ea_ptrs, chunk.easq_ptrs, chunk.numels, chunk.shadows, strict=True
            ):
                g = p.grad
                if g is None:
                    return False
                state = state_map.get(p)
                if not state:
                    return False
                p_loc = p._local_tensor if type(p) is DTensor else to_local(p)
                ea = state["exp_avg"]
                ea_loc = ea._local_tensor if type(ea) is DTensor else to_local(ea)
                easq = state["exp_avg_sq"]
                easq_loc = easq._local_tensor if type(easq) is DTensor else to_local(easq)
                g_loc = g._local_tensor if type(g) is DTensor else to_local(g)
                if (
                    shadow_for_update(p) is not shadow
                    or p_loc.data_ptr() != p_ptr
                    or ea_loc.data_ptr() != ea_ptr
                    or easq_loc.data_ptr() != easq_ptr
                    or g_loc.dtype != chunk.grad_dtype
                    or g_loc.device != dev
                    or g_loc.numel() != n
                    or not g_loc.is_contiguous()
                    or ((g_loc.data_ptr() & 15) == 0) != aligned
                ):
                    return False
                grads.append(g_loc)
            g_base = grads[0]
            gb_ptr = g_base.data_ptr()
            g_esize = g_base.element_size()
            g_offs: list[int] = []
            for g_loc in grads:
                boff = g_loc.data_ptr() - gb_ptr
                if boff % g_esize:
                    return False
                g_offs.append(boff // g_esize)
            chunk_grads.append((g_base, g_offs))

        # Validation succeeded: advance step counters identically to the uncached loop.
        first_step: int | None = None
        uniform_step = True
        for p in plan.all_params:
            state = self.state[p]
            s_next = state["step"] + 1
            state["step"] = s_next
            if first_step is None:
                first_step = s_next
            elif uniform_step and s_next != first_step:
                uniform_step = False

        # Precompute per-group hparams once for uniform steps.
        group_hp_cols: list[Tensor] | None = None
        base_mix = _splitmix64(_SR_KEY ^ first_step) if (uniform_step and first_step is not None) else 0
        if uniform_step and first_step is not None:
            group_hp_cols = []
            for g in self.param_groups:
                b1, b2 = g["betas"]
                hp = (*_step_hparams(g, first_step), 1.0 - b1, 1.0 - b2)
                group_hp_cols.append(torch.tensor(hp, dtype=torch.float32).unsqueeze(1))

        staging = self._pinned_staging
        for slot, (chunk, (g_base, g_offs)) in enumerate(zip(plan.chunks, chunk_grads, strict=True)):
            nt = len(chunk.params)
            packed, done_ev = _acquire_tables(staging, slot, nt)
            idx_view, hp_view = _table_views(packed, nt)
            idx_view.copy_(chunk.idx_template)
            if not chunk.is_fp32 and self._step_window is None:
                if uniform_step:
                    seeds = [_splitmix64(base_mix ^ idx) & _SR_SEED_MASK for idx in chunk.sr_indices]
                else:
                    seeds = [
                        sr_seed_pair(_SR_KEY, self.state[p]["step"], idx)[0]
                        for p, idx in zip(chunk.params, chunk.sr_indices, strict=True)
                    ]
                idx_view[2] = torch.tensor(seeds, dtype=torch.int64)
            if self._wide_expert_step:
                idx_view[4].numpy()[:] = g_offs
            else:
                idx_view[4] = torch.tensor(g_offs, dtype=torch.int64)
            if group_hp_cols is not None and chunk.uniform_group_idx is not None:
                hp_view.copy_(group_hp_cols[chunk.uniform_group_idx].expand(8, nt))
            else:
                hp_rows = []
                for p, g_idx in zip(chunk.params, chunk.group_indices, strict=True):
                    grp = self.param_groups[g_idx]
                    b1, b2 = grp["betas"]
                    hp_rows.append((*_step_hparams(grp, self.state[p]["step"]), 1.0 - b1, 1.0 - b2))
                hp_view.copy_(torch.tensor(list(zip(*hp_rows, strict=True)), dtype=torch.float32))
            index_dev, hparams_dev = _upload_tables(packed, done_ev, chunk.device, nt)
            if self._step_window is not None:
                self._step_window.select(
                    chunk.group_indices, None if chunk.is_fp32 else chunk.sr_indices, index_dev, hparams_dev
                )
            g_scale = scale_for(chunk.device, chunk.is_expert)
            _adam_bf16_sr_kernel[(chunk.num_programs,)](
                chunk.p_base,
                g_base,
                chunk.ea_base,
                chunk.easq_base,
                index_dev,
                hparams_dev,
                nt,
                g_scale if g_scale is not None else g_base,
                skip if skip is not None else g_base,
                HAS_GRAD_SCALE=g_scale is not None,
                HAS_SKIP=skip is not None,
                WRITE_SHADOW=chunk.shadows[0] is not None,
                TABLE_SIZE=chunk.table_size,
                IS_FP32=chunk.is_fp32,
                STREAM_FP32=_stream_fp32(chunk.device, chunk.is_fp32),
                **_adam_launch_shape(self._wide_expert_step and chunk.is_expert and chunk.is_fp32
                                     and chunk.grad_dtype == torch.bfloat16
                                     and torch.cuda.get_device_capability(chunk.device) == (9, 0)),
                **chunk.spec_kwargs,
            )
        if plan.fused_params:
            torch.autograd.graph.increment_version(list(plan.fused_params))
            for chunk in plan.chunks:
                if chunk.shadows[0] is not None:
                    for param, shadow in zip(chunk.params, chunk.shadows, strict=True):
                        finish_shadow_update(param, shadow)
        return True

    def _take_step_skip(self, param_groups: list[dict]) -> Tensor | None:
        """A skipped kernel preserves both moments. Only newly allocated state needs a snapshot."""
        flag, self._armed_skip = self._armed_skip, None
        self._state_before_step = [] if flag is not None else None
        return flag

    def settle_step(self, skipped: bool) -> None:
        # Both launch paths increment every counter, including parameters without a gradient.
        if skipped and self._state_before_step is not None:
            if self._state_before_step:
                # The plan also tracks parameters with no gradient whose new counters will disappear.
                self._static_plan = None
            for group in self.param_groups:
                for param in group["params"]:
                    self.state[param]["step"] -= 1
        super().settle_step(skipped)

    def defer_grad_norm(self, norm: Tensor, limit: float) -> None:
        """Compute the coefficient inside Adam after the global reduction."""
        self._grad_scale = (norm.detach(), float(limit))

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def defer_expert_grad_divisor(self, expert_ids: set[int], divisor: int) -> None:
        """Fold single-group expert gradient division ``1 / divisor`` (power-of-two exact exponent shift in bf16)
        into the next :meth:`step` instead of launching a separate full-pass ``div_`` sweep over expert grads."""
        self._expert_grad_div = (expert_ids, int(divisor))

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        self._expert_grad_div = None
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        expert_grad_div, self._expert_grad_div = self._expert_grad_div, None
        expert_ids: set[int] = expert_grad_div[0] if expert_grad_div is not None else set()
        expert_divisor = expert_grad_div[1] if expert_grad_div is not None else 1
        expert_scales: dict[torch.device, Tensor] = {}

        def _scale_for(device: torch.device, is_expert: bool) -> Tensor | None:
            if not is_expert or expert_divisor == 1:
                return grad_scale
            if device not in expert_scales:
                inv = 1.0 / expert_divisor
                if grad_scale is not None:
                    expert_scales[device] = grad_scale * inv
                else:
                    key = (device, expert_divisor)
                    scalar = self._expert_div_scalars.get(key)
                    if scalar is None:
                        scalar = torch.tensor(inv, dtype=torch.float32, device=device)
                        self._expert_div_scalars[key] = scalar
                    expert_scales[device] = scalar
            return expert_scales[device]

        window = self._step_window
        if window is None:
            skip = self._take_step_skip(self.param_groups)
        else:
            skip, self._armed_skip = self._armed_skip, None
            if skip is None:
                raise RuntimeError("Deferred AdamW requires a device verdict on every step")
        if self._cuda_hashes is not None and try_step(
            self, _step_hparams, _SR_KEY, grad_scale, skip, expert_ids, expert_divisor, window
        ):
            if window is not None:
                window.index.add_(~skip)
            return loss
        grad_scale = resolve_scale(grad_scale)
        if window is not None:
            window.prepare(self.param_groups)
        has_expert_div = expert_divisor > 1 and bool(expert_ids)
        cached_plan = getattr(self, "_static_plan", None)
        if cached_plan is not None:
            if self._try_run_static_plan(cached_plan, expert_ids, has_expert_div, _scale_for, skip):
                if window is not None:
                    window.index.add_(~skip)
                return loss
            self._static_plan = None

        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        pending_meta: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
        built_chunks: list[_AdamChunkPlan] = []
        can_cache = self._use_triton
        no_grad_params: list[Tensor] = []
        all_params: list[Tensor] = []
        fused_params = []
        shadow_writes = []
        staging = getattr(self, "_pinned_staging", None)
        sr_cache = getattr(self, "_sr_param_indices", None)
        launch_slot = 0
        for g_idx, group in enumerate(self.param_groups):
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            beta1_g, beta2_g = group["betas"]
            one_minus_b1, one_minus_b2 = 1.0 - beta1_g, 1.0 - beta2_g
            group_hparams_cache: dict[int, tuple[float, float, float, float, float, float, float, float]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                all_params.append(p)
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state.get(p)
                if not state:
                    if self._state_before_step is not None:
                        self._state_before_step.append((p, None if state is None else {}))
                    state = self.state[p]
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step_num = state["step"] + 1
                state["step"] = step_num
                if p.grad is None:
                    no_grad_params.append(p)
                    continue

                is_expert = bool(expert_ids) and id(p) in expert_ids
                if sr_cache is not None:
                    p_idx = sr_cache.get(name)
                    if p_idx is None:
                        p_idx = sr_param_index(name)
                        sr_cache[name] = p_idx
                else:
                    p_idx = sr_param_index(name)

                use_fused_fp32 = (
                    p.dtype == torch.float32
                    and state["exp_avg"].dtype == torch.float32
                    and state["exp_avg_sq"].dtype == torch.float32
                    and p.grad.dtype in (torch.float32, torch.bfloat16)
                    and env_flag("HALO_OPT_FUSED_ADAMW_FP32", True)
                    and to_local(p).is_contiguous()
                    and to_local(p.grad).is_contiguous()
                    and to_local(state["exp_avg"]).is_contiguous()
                    and to_local(state["exp_avg_sq"]).is_contiguous()
                )
                if (p.dtype == torch.bfloat16 or use_fused_fp32) and self._use_triton and p.is_cuda:
                    fused_params.append(p)
                    hp = group_hparams_cache.get(step_num)
                    if hp is None:
                        hp = (*_step_hparams(group, step_num), one_minus_b1, one_minus_b2)
                        group_hparams_cache[step_num] = hp
                    update = _fused_update(p, name, state, group, param_index=p_idx, hparams=hp)
                    if not update.tensors[0].numel():
                        can_cache = False
                        continue
                    if update.shadow is not None:
                        shadow_writes.append((p, update.shadow))
                    launch_key = (is_expert, update.group_key)
                    launch = pending[launch_key]
                    meta = pending_meta[launch_key]
                    launch.append(update)
                    meta.append((g_idx, p_idx))
                    dev = update.tensors[0].device
                    if len(launch) == _tensors_per_launch(dev):
                        _fused_adam_bf16_step(
                            launch, _scale_for(dev, is_expert), skip, staging=staging, slot=launch_slot,
                            deferred=(window, meta) if window is not None else None,
                        )
                        if can_cache and staging is not None and dev.type == "cuda":
                            built_chunks.append(
                                _build_chunk_plan(is_expert, launch, [m[0] for m in meta], [m[1] for m in meta])
                            )
                        launch_slot += 1
                        launch.clear()
                        meta.clear()
                    continue
                if window is not None:
                    raise RuntimeError("Deferred AdamW requires contiguous fused parameters, gradients and moments")
                can_cache = False
                eff_scale = _scale_for(p.device, is_expert)
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        p.grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], p_idx),
                        eff_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                p_data = to_local(p).detach()
                exp_avg = to_local(state["exp_avg"])
                exp_avg_sq = to_local(state["exp_avg_sq"])
                grad_fp32 = to_local(p.grad).float()
                if eff_scale is not None:
                    grad_fp32 = grad_fp32 * eff_scale.to(device=grad_fp32.device, dtype=torch.float32)
                ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
                if skip is not None:
                    if p_data.dtype not in flagged_operands:
                        flagged_operands[p_data.dtype] = _flagged_fp32_operands(
                            skip, p_data.dtype, beta1, beta2, wd_factor, eps
                        )
                    skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
                    # A select, as a non-finite gradient survives multiplication by zero.
                    grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
                exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
                if group["weight_decay"] != 0.0:
                    p_data.mul_(p_decay)
                denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
                p_data.addcdiv_(exp_avg, denom, value=-step_size)

        for (is_expert, _group_key), launch in pending.items():
            if launch:
                dev = launch[0].tensors[0].device
                meta = pending_meta[(is_expert, _group_key)]
                _fused_adam_bf16_step(
                    launch, _scale_for(dev, is_expert), skip, staging=staging, slot=launch_slot,
                    deferred=(window, meta) if window is not None else None,
                )
                if can_cache and staging is not None and dev.type == "cuda":
                    built_chunks.append(
                        _build_chunk_plan(is_expert, launch, [m[0] for m in meta], [m[1] for m in meta])
                    )
                launch_slot += 1
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
            for param, shadow in shadow_writes:
                finish_shadow_update(param, shadow)
        if can_cache and built_chunks:
            # Launch expert chunks first: they hold ~85% of local params, overlapping GPU work with CPU staging of the rest.
            built_chunks.sort(key=lambda c: (not c.is_expert, -c.num_programs))
            self._static_plan = _AdamStaticPlan(
                group_param_ids=tuple(tuple(id(p) for p in g["params"]) for g in self.param_groups),
                expert_ids_ref=expert_ids if has_expert_div else None,
                has_expert_div=has_expert_div,
                chunks=tuple(built_chunks),
                fused_params=tuple(fused_params),
                no_grad_params=tuple(no_grad_params),
                all_params=tuple(all_params),
            )
        if window is not None:
            window.index.add_(~skip)
        if not getattr(self, "_post_step1_defragged", False):
            self._post_step1_defragged = True
            if (
                torch.cuda.is_available()
                and torch.cuda.memory_reserved() - torch.cuda.memory_allocated() > 2 * (1024**3)
            ):
                torch.cuda.empty_cache()
        return loss


def _maybe_enable_bf16_routed_expert_grads(model: torch.nn.Module, args: Any) -> int:
    """Store BF16 leaf gradients on FP32 routed expert banks when each bank receives one BF16 grouped-GEMM
    contribution per optimizer step, halving persistent routed-expert gradient VRAM while AdamWBF16 widens
    gradients back to FP32 before scaling and updating FP32 masters and moments."""
    if not env_flag("HALO_OPT_BF16_FP32_EXPERT_GRADS", True):
        return 0
    if not getattr(args, "bf16", False) or int(getattr(args, "gradient_accumulation_steps", 1)) != 1:
        return 0

    calls = module_calls(model)
    configured = 0
    saved_bytes = 0
    for module in model.modules():
        if not (hasattr(module, "_base_expert_named_params") and hasattr(module, "ep_config")):
            continue
        if calls.get(id(module), 1) > 1:
            continue
        ep_cfg = getattr(module, "ep_config", None)
        if (
            ep_cfg is None
            or not getattr(module, "fp32_experts", False)
            or not getattr(module, "_use_grouped_mm", False)
            or ep_cfg.experts_fsdp_managed
            or not ep_cfg.uses_backward_grad_hooks
            or (getattr(module, "_expert_adapters_enabled", False) and getattr(module, "_expert_lora_attrs", None))
            or (getattr(module, "_lowp", None) is not None and module._lowp.enabled)
        ):
            continue
        for _name, param in module._base_expert_named_params():
            if (
                param.requires_grad
                and param.dtype == torch.float32
                and param.ndim == 3
                and hasattr(param, "grad_dtype")
            ):
                param.grad_dtype = torch.bfloat16
                configured += 1
                saved_bytes += param.numel() * 2
    if configured and is_global_main_process():
        logger.info(
            f"✓ BF16 routed-expert grad storage enabled on {configured} FP32 banks "
            f"(saves {saved_bytes / (1024**3):.2f} GiB/rank; FP32 clip/scale/update preserved)"
        )
    return configured


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    _maybe_enable_bf16_routed_expert_grads(model, args)
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    optimizer._wide_expert_step = any(getattr(m, "_hf_direct_cast_grad", False) for m in model.modules())
    if optimizer._wide_expert_step and env_flag("HALO_OPT_HF_EXPERT_SHADOW"):
        for module in model.modules():
            if (getattr(module, "_hf_direct_cast_grad", False)
                    and not getattr(module, "_hf_fp8_moe", False)
                    and module._use_grouped_mm and not module.ep_config.experts_fsdp_managed
                    and not module._expert_lora_attrs
                    and not (module._lowp is not None and module._lowp.enabled)):
                for _, param in module._base_expert_named_params():
                    if (type(param) is torch.nn.Parameter and param.is_cuda and param.requires_grad
                            and param.dtype == torch.float32 and param.ndim == 3 and param.is_contiguous()):
                        register_expert_shadow(param)
    if is_global_main_process():
        bf16_params = [p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params (AdamW, fused when eligible)"
        )
    return optimizer
