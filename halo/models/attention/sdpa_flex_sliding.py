"""Sliding and wide-head attention dispatch, including verified packed causal masks."""

from __future__ import annotations

import logging
from functools import cache, lru_cache
from importlib.util import find_spec

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from torch.utils.checkpoint import checkpoint
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

try:
    from flash_attn import flash_attn_func as _flash_attn_func
    from flash_attn import flash_attn_varlen_func as _flash_attn_varlen_func
except ImportError:
    _flash_attn_func = None
    _flash_attn_varlen_func = None

try:
    from flash_attn.cute import flash_attn_varlen_func as _flash_attn_cute_varlen_func
except ImportError:
    _flash_attn_cute_varlen_func = None

from halo.env import env_flag
from halo.hardware import is_blackwell_gpu, is_hopper_gpu
from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype
from halo.kernels.gemma4_attention_policy import SlidingPlan, flash_shape, flash_sliding_enabled, sliding_plan
from halo.kernels.gemma4_flash512 import flash512_attention
from halo.kernels.gemma4_perf import ledger, nvtx_range
from halo.kernels.global_masked_softmax import (
    fused_fp32_score_masked_softmax,
    fused_global_softmax_enabled,
)
from halo.log import warn_once
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import AttentionCall, attention_call, attention_calls, has_sliding_window_layers
from halo.models.attention.selection import (
    FLASH_MAX_HEAD_DIM,
    declared_model_class,
    effective_attn_implementation,
    has_attention_logit_softcap,
    has_head_dim_beyond_flash,
)
from halo.runtime.device_caps import BF16_TARGETS

logger = logging.getLogger(__name__)

SDPA_FLEX_SLIDING = "sdpa_flex_sliding"

# A call carrying any of these keeps SDPA.
_SDPA_ONLY_KWARGS = ("s_aux", "softcap", "position_bias")

# Saved for backward per score: only the 16-bit probabilities under fused masked softmax (2 B),
# or the fp32 softmax output plus 16-bit weights under eager softmax (6 B).
_SAVED_BYTES_PER_SCORE = 2 if fused_global_softmax_enabled() else 6
# 16 heads at 4,096 tokens per row; past it a global layer moves to mem-efficient SDPA.
MATMUL_GLOBAL_BUDGET_BYTES = (1 * 2**30) if fused_global_softmax_enabled() else (2 * 2**30)
# The original matmul budget covers six bytes per score (FP32 softmax plus BF16 weights).
_FP32_SOFTMAX_MAX_SCORES = (2 * 2**30) // 6
# Opt-in Flash512 paired-screen threshold: when HALO_OPT_GEMMA_FLASH512_ENABLE=1, route
# Gemma 4 BF16 global attention from 128M scores (2048x2 and 4096x1) through Flash512.
_FLASH512_OPTIN_MAX_FULL_SCORES = 128 * 1024 * 1024 - 1
# Retain FP32 global attention probabilities without recomputation up to 128M scores
# (1024x1, 1024x4, 2048x1, 2048x2) at seq <= 8192; 4096x1 (256M) still checkpoints.
_GEMMA4_FP32_PROB_RETAIN_MAX_SCORES = 128 * 1024 * 1024

# Tuned on Gemma 4's head_dim-256 sliding layers on SM100+ and SM90 (Hopper). A length-dependent choice would be a
# guard the compiled kernel recompiles on.
_SM100_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 64,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "num_warps": 8,
    "num_stages": 2,
}
# Backward-only tile tuning on SM90 (Hopper): keeps the stock forward kernel bit-exact for
# first-step loss parity while widening the
# backward dQ/dKV tiles from 32x64/64x32 to 64x64 across all 25 sliding layers.
_SM90_SLIDING_KERNEL_OPTIONS = {
    "BLOCK_M1": 64,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 64,
}
_TUNED_HEAD_DIM = 256

# FlexAttention's block-sparsity tile.
_TILE = 128
# The narrowest query/key or value head Inductor's FlexAttention kernel takes (``tl.dot``'s minimum); a narrower
# one keeps SDPA, as a head wider than FLASH_MAX_HEAD_DIM does.
FLEX_MIN_HEAD_DIM = 16
# Query rows of a dense mask reduced to key runs per pass, to bound the temporaries.
_INTERVAL_ROWS = 256
_HAS_TRITON = find_spec("triton") is not None

# On the dense mask (empty for a mask SDPA serves), so every layer of a forward shares them and they are freed with it.
_BLOCK_MASKS_ATTR = "_flex_sliding_block_masks"
_INTERVALS_ATTR = "_flex_sliding_intervals"
_DOCUMENTS_ATTR = "_flex_sliding_documents"
_SLIDING_DOCUMENTS_ATTR = "_flex_sliding_window_documents"
_FLASH_SLIDING_FA4_MIN_SEQ = 4096
_FLASH_SLIDING_FA4_MIN_TOKENS = 4096
# ``custom_mask_type`` of the mem-efficient kernel: causal from each document's first query and key.
_CAUSAL_FROM_TOP_LEFT = 1


@cache
def flash_sliding_fa4_enabled() -> bool:
    return env_flag("HALO_OPT_FLASH_SLIDING_FA4", True)

# Dynamo keys recompile_limit (default 8) per Python function code object. Giving B>1 its own
# thin wrapper function isolates its Dynamo cache from single-row calls.
def _flex_attention_batched(*args, **kwargs):
    return flex_attention(*args, **kwargs)


_compiled_flex = torch.compile(flex_attention, dynamic=True)
_compiled_flex_batched = torch.compile(_flex_attention_batched, dynamic=True)

# The deterministic-algorithms mode the warm-up compiled under, ``None`` in a process that ran none.
_warmed_deterministic: bool | None = None

_warned_unwarmed_calls: set[tuple] = set()


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def _row_bounds(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mark holes with first=-1 and empty rows with (K, -1)."""
    q_len, kv_len = allowed.shape
    first = torch.empty(q_len, dtype=torch.int32, device=allowed.device)
    last = torch.empty_like(first)
    for start in range(0, q_len, _INTERVAL_ROWS):
        rows = allowed[start : start + _INTERVAL_ROWS]
        count = rows.sum(dim=-1, dtype=torch.int32)
        lo = rows.view(torch.uint8).argmax(dim=-1)  # the first allowed key (0 for an empty row)
        runs = rows[:, 0].to(torch.int32) + (rows[:, 1:] & ~rows[:, :-1]).sum(dim=-1, dtype=torch.int32)
        empty = count == 0
        first[start : start + rows.shape[0]] = torch.where(runs > 1, -1, torch.where(empty, kv_len, lo))
        last[start : start + rows.shape[0]] = torch.where(empty, -1, lo + count - 1)
    return first, last


def key_intervals(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return row-wise contiguous key intervals, or None for a mask with holes."""
    first, last = _row_bounds(allowed)
    return (first, last) if (first >= 0).all().item() else None


def interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    """Both sides padded to whole tiles. The mask function compares against the two ``[Q]`` bounds, as a ``[Q, K]``
    grid's flattened offset outgrows int32 past about 46k tokens."""
    return _interval_block_mask(first[None], last[None], kv_len)


def _interval_block_mask(first: torch.Tensor, last: torch.Tensor, kv_len: int) -> BlockMask:
    batch, q_len = first.shape
    q_pad, kv_pad = q_len + _pad_to_tile(q_len), kv_len + _pad_to_tile(kv_len)
    first = torch.nn.functional.pad(first, (0, q_pad - q_len), value=kv_pad)
    last = torch.nn.functional.pad(last, (0, q_pad - q_len), value=-1)
    tile_first, tile_last = first.view(batch, -1, _TILE), last.view(batch, -1, _TILE)
    starts = torch.arange(0, kv_pad, _TILE, device=first.device, dtype=torch.int32)
    ends = starts + _TILE - 1
    full = (tile_first.amax(dim=-1, keepdim=True) <= starts) & (tile_last.amin(dim=-1, keepdim=True) >= ends)
    reached = (tile_first.amin(dim=-1, keepdim=True) <= ends) & (tile_last.amax(dim=-1, keepdim=True) >= starts)
    partial = reached & ~full

    def blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[:, None], indices[:, None]

    if batch == 1:
        row_first, row_last = first[0], last[0]

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx >= row_first[q_idx]) & (kv_idx <= row_last[q_idx])
    else:

        def mask_mod(b, h, q_idx, kv_idx):
            return (kv_idx >= first[b, q_idx]) & (kv_idx <= last[b, q_idx])

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=_TILE, mask_mod=mask_mod, seq_lengths=(q_pad, kv_pad)
    )


def _mask_bounds(attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    attr = "_flex_sliding_raw_intervals"
    if hasattr(attention_mask, attr):
        return getattr(attention_mask, attr)
    batch, heads, queries, keys = attention_mask.shape
    if (
        _HAS_TRITON
        and attention_mask.is_cuda
        and attention_mask.layout == torch.strided
        and attention_mask.dtype == torch.bool
        and heads == 1
        and 0 < batch < 65536
        and 0 < queries < 2**31
        and 0 < keys <= 2**30
        and env_flag("HALO_OPT_FAST_SLIDING_MASK", True)
    ):
        from halo.kernels.mask_intervals import cuda_interval_bounds  # noqa: PLC0415

        intervals = cuda_interval_bounds(attention_mask)
    else:
        rows = [_row_bounds(row[0]) for row in attention_mask.to(torch.bool)]
        intervals = tuple(torch.stack(values) for values in zip(*rows, strict=True))
    setattr(attention_mask, attr, intervals)
    return intervals


def _mask_intervals(attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    attr = _INTERVALS_ATTR
    if not hasattr(attention_mask, attr):
        if not attention_mask.numel():
            return None
        first, last = _mask_bounds(attention_mask)
        setattr(attention_mask, attr, (first, last) if (first >= 0).all().item() else None)
    return getattr(attention_mask, attr)


def row_block_masks(attention_mask: torch.Tensor) -> list[BlockMask] | None:
    """Build the list of one-row masks used by the per-row FlexAttention path."""
    if not hasattr(attention_mask, _BLOCK_MASKS_ATTR):
        intervals = _mask_intervals(attention_mask)
        masks = (
            None
            if intervals is None
            else [
                interval_block_mask(first, last, attention_mask.shape[-1])
                for first, last in zip(*intervals, strict=True)
            ]
        )
        setattr(attention_mask, _BLOCK_MASKS_ATTR, masks)
    return getattr(attention_mask, _BLOCK_MASKS_ATTR)


def _attention_masks(mask: torch.Tensor) -> BlockMask | list[BlockMask] | None:
    if mask.is_cuda and mask.shape[0] > 1 and env_flag("HALO_OPT_BATCHED_SLIDING_FLEX", True):
        attr = "_flex_sliding_batched_block_mask"
        if not hasattr(mask, attr):
            intervals = _mask_intervals(mask)
            blocks = None if intervals is None else _interval_block_mask(*intervals, mask.shape[-1])
            setattr(mask, attr, blocks)
        return getattr(mask, attr)
    return row_block_masks(mask)


def _build_band(seq, window, device):
    band = torch.ones((seq, seq), dtype=torch.bool, device=device)
    if window is None:
        # Eager global attention consumes the blocked positions.
        return band.triu_(1)
    return band.tril_().triu_(1 - window)


@lru_cache(maxsize=2)
def _cached_band(seq, window, device, stream):
    # A training backward may save a boolean mask first built during evaluation.
    with torch.inference_mode(False):
        return _build_band(seq, window, device)


def _attention_band(seq, window, device):
    # Keep document metadata on fresh views. Never share storage between streams.
    if device.type == "cuda" and seq <= 4096 and not torch.cuda.is_current_stream_capturing():
        return _cached_band(seq, window, device, torch.cuda.current_stream(device))
    return _build_band(seq, window, device)


def gemma4_unpadded_masks(config, input_ids, attention_mask):
    """Build one sliding mask for all unpadded rows. Cache document offsets without reading the device mask."""
    window = getattr(config, "sliding_window", None)
    if (
        getattr(config, "_attn_implementation", None) != SDPA_FLEX_SLIDING
        or getattr(config, "use_bidirectional_attention", None) == "all"
        or getattr(config, "is_causal", True) is False
        or set(getattr(config, "layer_types", None) or ()) != {"sliding_attention", "full_attention"}
        or not isinstance(window, int)
        or window < 2
        or not isinstance(attention_mask, torch.Tensor)
        or attention_mask.device != input_ids.device
        or attention_mask.ndim != 2
        or attention_mask.shape != input_ids.shape
        or not 0 < input_ids.numel() < 2**31
    ):
        return attention_mask
    torch._assert_async(attention_mask.bool().all(), "Gemma unpadded batch contains masked tokens")
    batch, seq = input_ids.shape
    mask = None
    if seq >= window:
        device = input_ids.device
        # The explicit mask keeps the SDPA fallback valid. Flash and Flex can consume its metadata directly.
        band = _attention_band(seq, window, device)
        mask = band.expand(batch, 1, seq, seq)
        offsets = torch.arange(0, (batch + 1) * seq, seq, dtype=torch.int32, device=device)
        setattr(mask, _SLIDING_DOCUMENTS_ATTR, {window: (offsets, seq)})
        last = torch.arange(seq, dtype=torch.int32, device=device).expand(batch, seq)
        first = (last + (1 - window)).clamp_min_(0)
        setattr(mask, _INTERVALS_ATTR, (first, last))
    return {"full_attention": None, "sliding_attention": mask}


def _packed_documents(mask: torch.Tensor, window: int | None) -> tuple[torch.Tensor, int] | None:
    if mask.ndim != 4 or mask.shape[1] != 1 or mask.shape[2] != mask.shape[3] or not mask.numel():
        return None
    batch, _, seq, _ = mask.shape
    first, last = _mask_bounds(mask)
    pos = torch.arange(seq, dtype=torch.int32, device=first.device)
    begins = first == pos
    doc_start = torch.where(begins, pos, 0).cummax(dim=1).values
    expected = doc_start if window is None else torch.maximum(doc_start, pos - (window - 1))
    valid = ((last == pos) & (first == expected)).all()
    # Empty output encodes rejection; this single dynamic-size extraction
    # checks holes, padding, causality and boundaries across the entire batch.
    starts = (begins & valid).reshape(-1).nonzero().flatten().to(torch.int32)
    if not starts.numel():
        return None
    cu_seqlens = torch.cat((starts, starts.new_full((1,), batch * seq)))
    # Sliding FA accepts an upper bound. The wide global kernel uses the
    # actual maximum; one document per row makes that available from shape.
    max_len = seq if window is not None or starts.numel() == batch else int(cu_seqlens.diff().max())
    return cu_seqlens, max_len


def causal_documents(attention_mask: torch.Tensor) -> tuple[torch.Tensor, int] | None:
    """Recognize packed causal masks and return document offsets and the longest document."""
    if not hasattr(attention_mask, _DOCUMENTS_ATTR):
        setattr(attention_mask, _DOCUMENTS_ATTR, _packed_documents(attention_mask, None))
    return getattr(attention_mask, _DOCUMENTS_ATTR)


def sliding_documents(attention_mask: torch.Tensor, window: int) -> tuple[torch.Tensor, int] | None:
    """Return document offsets and a length bound for exact causal sliding-window masks."""
    if window < 2:
        return None
    cache = getattr(attention_mask, _SLIDING_DOCUMENTS_ATTR, None)
    if cache is not None and window in cache:
        return cache[window]
    documents = _packed_documents(attention_mask, window)
    if cache is None:
        cache = {}
        setattr(attention_mask, _SLIDING_DOCUMENTS_ATTR, cache)
    cache[window] = documents
    return documents


def _gemma4_full_scores(module, dim, dtype, scores):
    # A change in softmax reduction order can change the experts selected downstream.
    max_scores = _FP32_SOFTMAX_MAX_SCORES
    if env_flag("HALO_OPT_GEMMA_FLASH512_ENABLE", False) and env_flag("HALO_OPT_GEMMA4_FLASH512", True):
        max_scores = min(max_scores, _FLASH512_OPTIN_MAX_FULL_SCORES)
    return (
        dim == 512
        and dtype == torch.bfloat16
        and getattr(getattr(module, "config", None), "model_type", None) == "gemma4_text"
        and scores <= max_scores
    )


def _sliding_plan(module, batch, seq, dim, dtype, device, mask, window, *, eligible=True):
    documents = None
    short_bf16 = dtype == torch.bfloat16 and getattr(getattr(module, "config", None), "model_type", None) == "gemma4_text"
    use_flash = (
        eligible
        and dtype in (torch.bfloat16, torch.float16)
        and flash_sliding_enabled()
        and _flash_attn_varlen_func is not None
        and flash_shape(batch, seq, dim, window, short_bf16=short_bf16)
    )
    if use_flash and mask is None:
        use_flash = _flash_attn_func is not None
    elif use_flash:
        if mask.device == device and mask.dtype == torch.bool and mask.shape == (batch, 1, seq, seq):
            documents = sliding_documents(mask, window)
        use_flash = documents is not None
    # Wide global attention switches to the same token-major layout as Flash beyond the score budget.
    global_varlen = False
    if eligible and window is None and mask is None and dim > FLASH_MAX_HEAD_DIM:
        scores = batch * seq * seq * module.config.num_attention_heads
        global_varlen = not _gemma4_full_scores(module, dim, dtype, scores) and (
            scores * _SAVED_BYTES_PER_SCORE > MATMUL_GLOBAL_BUDGET_BYTES
            or (dim == 512 and short_bf16 and env_flag("HALO_OPT_GEMMA4_FLASH512", True))
        )
    return SlidingPlan(module, mask, window, (batch, seq, dim, dtype, device), use_flash, documents, global_varlen)


def gemma4_sliding_plan(module, hidden, mask, args, kwargs):
    # KV reuse and generation caches can change length after RoPE. Resolve
    # those calls from the actual projected tensors at the registry instead.
    if (module.is_kv_shared_layer or kwargs.get("past_key_values") is not None or kwargs.get("cache") is not None
            or (len(args) > 1 and args[1] is not None)):
        return None
    eligible = (
        hidden.is_cuda and module.is_causal and kwargs.get("is_causal") is not False
        and not kwargs.get("output_attentions") and not (module.training and module.attention_dropout)
        and all(kwargs.get(k) is None for k in _SDPA_ONLY_KWARGS)
    )
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else hidden.dtype
    return _sliding_plan(module, *hidden.shape[:2], module.head_dim, dtype, hidden.device, mask, module.sliding_window,
                         eligible=eligible)


def _compatible_flash_qkv(query, key, value):
    return (
        query.dtype in (torch.bfloat16, torch.float16) and key.dtype == query.dtype == value.dtype
        and query.device == key.device == value.device and key.shape == value.shape
        and query.shape[0] == key.shape[0] and query.shape[2:] == key.shape[2:]
        and key.shape[1] > 0 and query.shape[1] % key.shape[1] == 0
    )


@nvtx_range("gemma4/attention/sliding")
def _flash_varlen_sliding_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int] | None,
    scaling: float,
    window: int,
) -> torch.Tensor:
    """Run FlashAttention causal sliding-window attention (FA4 CuTe-DSL on Hopper/Blackwell >=4k seq,
    FA2 varlen on >=2k tokens). Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    total_tokens = batch * seq
    query, key, value = to_autocast_dtype(query, key, value)
    deterministic = torch.are_deterministic_algorithms_enabled()
    win = (window - 1, 0)
    qt = query.transpose(1, 2).contiguous()
    kt = key.transpose(1, 2).contiguous()
    vt = value.transpose(1, 2).contiguous()
    use_fa4 = (
        flash_sliding_fa4_enabled()
        and _flash_attn_cute_varlen_func is not None
        and documents is not None
        and seq >= _FLASH_SLIDING_FA4_MIN_SEQ
        and total_tokens >= _FLASH_SLIDING_FA4_MIN_TOKENS
        and not deterministic
        and (is_hopper_gpu() or is_blackwell_gpu())
    )
    with torch.autocast(query.device.type, enabled=False):
        if documents is None:
            assert _flash_attn_func is not None
            return _flash_attn_func(
                qt, kt, vt, softmax_scale=scaling, causal=True, window_size=win, deterministic=deterministic
            )
        cu_seqlens, max_len = documents
        if use_fa4:
            assert _flash_attn_cute_varlen_func is not None
            out = _flash_attn_cute_varlen_func(
                qt.view(total_tokens, heads, dim),
                kt.view(total_tokens, kv_heads, dim),
                vt.view(total_tokens, kv_heads, dim),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_len,
                max_seqlen_k=max_len,
                softmax_scale=scaling,
                causal=True,
                window_size=win,
                pack_gqa=heads != kv_heads,
                deterministic=False,
            )
            if isinstance(out, tuple):
                out = out[0]
            return out.view(batch, seq, heads, dim)
        assert _flash_attn_varlen_func is not None
        out = _flash_attn_varlen_func(
            qt.view(total_tokens, heads, dim),
            kt.view(total_tokens, kv_heads, dim),
            vt.view(total_tokens, kv_heads, dim),
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            softmax_scale=scaling,
            causal=True,
            window_size=win,
            deterministic=deterministic,
        )
    return out.view(batch, seq, heads, dim)


def _padded(tensor: torch.Tensor) -> torch.Tensor:
    padding = _pad_to_tile(tensor.shape[-2])
    return torch.nn.functional.pad(tensor, (0, 0, 0, padding)).contiguous() if padding else tensor.contiguous()


@nvtx_range("gemma4/attention/flex")
def _block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_masks: BlockMask | list[BlockMask],
    scaling: float | None,
) -> torch.Tensor:
    """Returns ``[B, S, H, D]``."""
    q_len = query.shape[-2]
    # fp32 rotary output beside 16-bit values would otherwise be a graph the warm-up never compiled.
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    if query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] == _TUNED_HEAD_DIM:
        if is_blackwell_gpu():
            kernel_options = _SM100_SLIDING_KERNEL_OPTIONS
        elif is_hopper_gpu():
            kernel_options = _SM90_SLIDING_KERNEL_OPTIONS
        else:
            kernel_options = None
    else:
        kernel_options = None

    def attend(q, k, v, blocks, compiled_fn):
        return compiled_fn(
            _padded(q),
            _padded(k),
            _padded(v),
            block_mask=blocks,
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
            kernel_options=kernel_options,
        )

    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        if isinstance(block_masks, BlockMask):
            fn = _compiled_flex if query.shape[0] == 1 else _compiled_flex_batched
            out = attend(query, key, value, block_masks, fn)
        else:
            rows = zip(query.split(1), key.split(1), value.split(1), block_masks, strict=True)
            out = torch.cat([attend(*row, _compiled_flex) for row in rows])
    return out[:, :, :q_len].transpose(1, 2).contiguous()


class _Fp32ScoreMatmul(torch.autograd.Function):
    """In at least fp32 at 16-bit GEMM speed (upcast inputs would run an fp32 GEMM, ~18x slower at Gemma 4's shapes).
    :func:`bmm_fp32` has no derivative on that path, hence the explicit backward."""

    @staticmethod
    def forward(ctx, query: torch.Tensor, key_t: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(query, key_t)
        return bmm_fp32(query, key_t)

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        query, key_t = ctx.saved_tensors
        grad = grad.to(query.dtype)
        grad_query = torch.bmm(grad, key_t.transpose(1, 2)) if ctx.needs_input_grad[0] else None
        grad_key_t = torch.bmm(query.transpose(1, 2), grad) if ctx.needs_input_grad[1] else None
        return grad_query, grad_key_t


# Below 256 MiB of fp32 scores (64M elements), eager fp32 softmax has small HBM footprint and exact
# fp32 backward precision. Larger score matrices use the fused masked softmax to reduce HBM traffic.
_FUSED_SOFTMAX_MIN_SCORES = 64 * 1024 * 1024


@nvtx_range("gemma4/attention/global_matmul")
def _matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    is_causal: bool,
    *,
    fuse_softmax: bool = True,
) -> torch.Tensor:
    """Two matmuls and a softmax over fp32 logits, as mem-efficient SDPA keeps them. Each KV group's query heads stack
    on the sequence axis, so no KV copy is made; masked scores take the dtype minimum, so no row softmaxes to NaN."""
    batch, heads, q_len, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    causal = attention_mask is None and is_causal and q_len > 1
    if causal:
        key, value = key[:, :, :q_len], value[:, :, :q_len]
    kv_len = key.shape[-2]
    q = query.reshape(batch * kv_heads, group * q_len, dim)
    k = key.reshape(batch * kv_heads, kv_len, dim)
    q, k = to_autocast_dtype(q, k)  # bmm's out_dtype form falls through autocast
    if (
        fuse_softmax
        and fused_global_softmax_enabled()
        and query.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and batch * kv_heads * group * q_len * kv_len >= _FUSED_SOFTMAX_MIN_SCORES
    ):
        allowed = None
        if not causal and attention_mask is not None:
            allowed = (
                attention_mask[:, :, None]
                if attention_mask.shape[1] == 1
                else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
            )
        probs = fused_fp32_score_masked_softmax(
            q,
            k.transpose(1, 2),
            allowed,
            batch=batch,
            kv_heads=kv_heads,
            group=group,
            q_len=q_len,
            kv_len=kv_len,
            causal=causal,
            scale=scaling,
        )
        out = torch.matmul(probs.view(batch, kv_heads, group * q_len, kv_len), value)
        return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()

    scores = _Fp32ScoreMatmul.apply(q, k.transpose(1, 2))
    scores = scores.view(batch, kv_heads, group, q_len, kv_len)

    if scaling != 1.0:
        scores.mul_(scaling)
    if causal and q_len == kv_len:
        blocked = _attention_band(q_len, None, query.device)
    elif causal:
        blocked = torch.ones(q_len, kv_len, dtype=torch.bool, device=query.device).triu_(1)
    elif attention_mask is not None:
        allowed = (
            attention_mask[:, :, None]
            if attention_mask.shape[1] == 1
            else attention_mask.view(batch, kv_heads, group, q_len, kv_len)
        )
        blocked = ~allowed
    else:
        blocked = None
    if blocked is not None:
        scores = scores.masked_fill(blocked, torch.finfo(scores.dtype).min)
    # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
    scores = torch.softmax(scores, dim=-1)
    out = torch.matmul(scores.to(query.dtype).view(batch, kv_heads, group * q_len, kv_len), value)
    return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()


class _VarlenCausalAttention(torch.autograd.Function):
    """The kernel SDPA runs these heads on, causal within each ``cu_seqlens`` document, over their own tiles."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        records_grad = any(ctx.needs_input_grad[:3])
        out, logsumexp, seed, offset, *_ = torch.ops.aten._efficient_attention_forward(
            query,
            key,
            value,
            None,
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            0.0,
            _CAUSAL_FROM_TOP_LEFT,
            compute_log_sumexp=records_grad,
            scale=scale,
        )
        if records_grad:
            ctx.save_for_backward(query, key, value, out, logsumexp, cu_seqlens, seed, offset)
            ctx.max_len, ctx.scale = max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        query, key, value, out, logsumexp, cu_seqlens, seed, offset = ctx.saved_tensors
        grad_query, grad_key, grad_value, _ = torch.ops.aten._efficient_attention_backward(
            grad.contiguous(),
            query,
            key,
            value,
            None,
            out,
            cu_seqlens,
            cu_seqlens,
            ctx.max_len,
            ctx.max_len,
            logsumexp,
            0.0,
            seed,
            offset,
            _CAUSAL_FROM_TOP_LEFT,
            False,
            scale=ctx.scale,
        )
        return grad_query, grad_key, grad_value, None, None, None


class _VarlenCausalGqaAttention(torch.autograd.Function):
    """Exact group-chunked varlen causal attention keeping K/V at ``kv_heads`` in saved tensors (no GQA repeat copy)."""

    @staticmethod
    def forward(ctx, query, key, value, cu_seqlens: torch.Tensor, max_len: int, scale: float) -> torch.Tensor:
        # query: [1, T, kv_heads, group, D], key/value: [1, T, kv_heads, D]
        group = query.shape[3]
        records_grad = any(ctx.needs_input_grad[:3])
        out = torch.empty_like(query)
        lses, seeds, offsets = [], [], []
        for g in range(group):
            q_g = query[:, :, :, g, :].contiguous()
            o_g, lse_g, seed_g, off_g, *_ = torch.ops.aten._efficient_attention_forward(
                q_g,
                key,
                value,
                None,
                cu_seqlens,
                cu_seqlens,
                max_len,
                max_len,
                0.0,
                _CAUSAL_FROM_TOP_LEFT,
                compute_log_sumexp=records_grad,
                scale=scale,
            )
            out[:, :, :, g, :].copy_(o_g)
            if records_grad:
                lses.append(lse_g)
                seeds.append(seed_g)
                offsets.append(off_g)
        if records_grad:
            ctx.save_for_backward(query, key, value, out, cu_seqlens, *lses, *seeds, *offsets)
            ctx.group, ctx.max_len, ctx.scale = group, max_len, scale
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        saved = ctx.saved_tensors
        query, key, value, out, cu_seqlens = saved[:5]
        group = ctx.group
        lses = saved[5 : 5 + group]
        seeds = saved[5 + group : 5 + 2 * group]
        offsets = saved[5 + 2 * group : 5 + 3 * group]
        grad_q = torch.empty_like(query)
        grad_k_acc = torch.zeros_like(key, dtype=torch.float32)
        grad_v_acc = torch.zeros_like(value, dtype=torch.float32)
        for g in range(group):
            dq_g, dk_g, dv_g, _ = torch.ops.aten._efficient_attention_backward(
                grad[:, :, :, g, :].contiguous(),
                query[:, :, :, g, :].contiguous(),
                key,
                value,
                None,
                out[:, :, :, g, :].contiguous(),
                cu_seqlens,
                cu_seqlens,
                ctx.max_len,
                ctx.max_len,
                lses[g],
                0.0,
                seeds[g],
                offsets[g],
                _CAUSAL_FROM_TOP_LEFT,
                False,
                scale=ctx.scale,
            )
            grad_q[:, :, :, g, :].copy_(dq_g)
            grad_k_acc.add_(dk_g)
            grad_v_acc.add_(dv_g)
        return grad_q, grad_k_acc.to(key.dtype), grad_v_acc.to(value.dtype), None, None, None


@nvtx_range("gemma4/attention/global_varlen")
def _varlen_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    documents: tuple[torch.Tensor, int],
    scaling: float,
) -> torch.Tensor:
    """Exact varlen causal attention; chunks across GQA query groups to avoid saving repeated K/V. Returns ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    query, key, value = to_autocast_dtype(query, key, value)

    with torch.autocast(query.device.type, enabled=False):
        if group > 1:
            q_gqa = query.transpose(1, 2).reshape(1, batch * seq, kv_heads, group, dim).contiguous()
            k_gqa = key.transpose(1, 2).reshape(1, batch * seq, kv_heads, dim).contiguous()
            v_gqa = value.transpose(1, 2).reshape(1, batch * seq, kv_heads, dim).contiguous()
            out = _VarlenCausalGqaAttention.apply(q_gqa, k_gqa, v_gqa, *documents, scaling)
            return out.view(batch, seq, heads, dim)
        q_t = query.transpose(1, 2).reshape(1, batch * seq, heads, dim).contiguous()
        k_t = key.transpose(1, 2).reshape(1, batch * seq, heads, dim).contiguous()
        v_t = value.transpose(1, 2).reshape(1, batch * seq, heads, dim).contiguous()
        out = _VarlenCausalAttention.apply(q_t, k_t, v_t, *documents, scaling)
    return out.view(batch, seq, heads, dim)


def _flex_widths(head_dim: int, v_head_dim: int) -> bool:
    return min(head_dim, v_head_dim) >= FLEX_MIN_HEAD_DIM and head_dim <= FLASH_MAX_HEAD_DIM


def _flex_runs(call: AttentionCall) -> bool:
    return _flex_widths(call.head_dim, call.v_head_dim) and call.softcap is None


def _flex_call(module: torch.nn.Module) -> AttentionCall | None:
    call = attention_call(module)
    return call if call is not None and _flex_runs(call) else None


def _flex_serves(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    window: int | None,
    scaling: float | None,
) -> bool:
    """Whether FlexAttention takes a masked call: more queries than the window and one tile (a single-tile row gives
    the block mask size-1 dims, which Dynamo specializes on), and the heads, widths and scaling of the call the warm-up
    compiles for the module, so no call compiles mid-run."""
    if not (
        attention_mask is not None
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and _flex_widths(query.shape[-1], value.shape[-1])
        and query.shape[-2] > max(window or 0, _TILE)
    ):
        return False
    call = _flex_call(module)
    expected = None if call is None else (call.heads, call.kv_heads, call.head_dim, call.v_head_dim, call.scaling)
    made = (query.shape[1], key.shape[1], query.shape[-1], value.shape[-1], scaling)
    if made == expected:
        return True
    warn_once(
        logger,
        _warned_unwarmed_calls,
        (type(module).__name__, made),
        "%s: a %s call (query / KV heads, query / value widths, scaling) %s is not the call the FlexAttention "
        "warm-up compiles for its module, %s, so it runs SDPA",
        SDPA_FLEX_SLIDING,
        type(module).__name__,
        made,
        expected,
    )
    return False


def _varlen_serves(query: torch.Tensor, key: torch.Tensor, attention_mask: torch.Tensor | None) -> bool:
    return (
        attention_mask is not None
        and query.shape[-2] == key.shape[-2]
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and query.shape[-1] > FLASH_MAX_HEAD_DIM
    )


def _flash512_serves(module, query, key, value, mask):
    batch, heads, seq, dim = query.shape
    return (
        dim == 512
        and query.dtype == torch.bfloat16
        and getattr(getattr(module, "config", None), "model_type", None) == "gemma4_text"
        and env_flag("HALO_OPT_GEMMA4_FLASH512", True)
        and _compatible_flash_qkv(query, key, value)
        and 0 < batch * heads <= 65535
        and 0 < batch * heads * seq < 2**31 - 65536
        and (mask is None or (mask.device == query.device and _varlen_serves(query, key, mask)))
        and torch.cuda.get_device_capability(query.device) in BF16_TARGETS
    )


def flex_sliding_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Mem-efficient-only causal global calls within the budget on matmul attention, masked causal calls on
    FlexAttention, wide-head ones past the budget on mem-efficient attention per document, the rest on ``sdpa``."""
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and getattr(module, "is_causal", False)
        and all(kwargs.get(name) is None for name in _SDPA_ONLY_KWARGS)
    )
    mem_efficient_only = (
        eligible
        and sliding_window is None
        and query.shape[-1] == value.shape[-1]
        # SDPA would run this head on its mem-efficient kernel alone.
        and (query.shape[-1] > FLASH_MAX_HEAD_DIM or not torch.backends.cuda.flash_sdp_enabled())
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    scores = query.shape[:-1].numel() * key.shape[-2] if mem_efficient_only else 0
    full_scores = mem_efficient_only and _gemma4_full_scores(module, query.shape[-1], query.dtype, scores)
    if (
        mem_efficient_only
        and not full_scores
        and is_causal is not False
        and _flash512_serves(module, query, key, value, attention_mask)
    ):
        documents = None if attention_mask is None else causal_documents(attention_mask)
        if attention_mask is None or documents is not None:
            if ledger is not None:
                ledger.attention["global_flash512"] += 1
            offsets = None if documents is None else documents[0]
            return flash512_attention(query, key, value, offsets, scale), None
    if mem_efficient_only and (full_scores or scores * _SAVED_BYTES_PER_SCORE <= MATMUL_GLOBAL_BUDGET_BYTES):
        causal = module.is_causal if is_causal is None else is_causal
        if ledger is not None:
            ledger.attention["global_matmul"] += 1
        args = (query, key, value, attention_mask, scale, causal)
        retain_fp32 = (
            env_flag("HALO_OPT_GEMMA4_RETAIN_FP32_PROBS", True)
            and query.shape[-2] <= 8192
            and key.shape[-2] <= 8192
        )
        retain_limit = _GEMMA4_FP32_PROB_RETAIN_MAX_SCORES if retain_fp32 else _FUSED_SOFTMAX_MIN_SCORES - 1
        if full_scores and scores > retain_limit and torch.is_grad_enabled():
            # Recompute large FP32 probabilities instead of retaining them in every global layer.
            return checkpoint(
                _matmul_global_attention, *args, fuse_softmax=False, use_reentrant=False, preserve_rng_state=False
            ), None
        return _matmul_global_attention(*args, fuse_softmax=not full_scores), None
    if eligible and is_causal is not False and sliding_window is not None and _compatible_flash_qkv(query, key, value):
        plan = sliding_plan.get()
        geometry = (query.shape[0], query.shape[2], query.shape[3], query.dtype, query.device)
        if (plan is None or plan.module is not module or plan.mask is not attention_mask
                or plan.window != sliding_window or plan.geometry != geometry):
            plan = _sliding_plan(module, *geometry, attention_mask, sliding_window)
        if plan.use_flash:
            if ledger is not None:
                ledger.attention["sliding_flash"] += 1
            return _flash_varlen_sliding_attention(query, key, value, plan.documents, scale, sliding_window), None
    if eligible and _flex_serves(module, query, key, value, attention_mask, sliding_window, scaling):
        block_masks = _attention_masks(attention_mask)
        if block_masks is not None:
            if ledger is not None:
                ledger.attention["flex"] += 1
            return _block_sparse_attention(query, key, value, block_masks, scaling), None
    if mem_efficient_only and query.shape[-1] > FLASH_MAX_HEAD_DIM and query.shape[-2] == key.shape[-2]:
        if attention_mask is None:
            causal = module.is_causal if is_causal is None else is_causal
            if causal:
                b_sz, s_len = query.shape[0], query.shape[-2]
                cu = torch.arange(0, (b_sz + 1) * s_len, s_len, dtype=torch.int32, device=query.device)
                if ledger is not None:
                    ledger.attention["global_varlen"] += 1
                return _varlen_causal_attention(query, key, value, (cu, s_len), scale), None
        elif _varlen_serves(query, key, attention_mask):
            documents = causal_documents(attention_mask)
            if documents is not None:
                if ledger is not None:
                    ledger.attention["global_varlen"] += 1
                return _varlen_causal_attention(query, key, value, documents, scale), None
    if ledger is not None:
        ledger.attention["sdpa"] += 1
    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_flex_sliding_attention() -> str:
    if SDPA_FLEX_SLIDING not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, flex_sliding_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_FLEX_SLIDING, sdpa_mask)
        logger.info(
            f"Registered attention '{SDPA_FLEX_SLIDING}': masked causal layers (sliding windows, packed "
            "documents) on compiled block-sparse FlexAttention, mem-efficient-only global layers on matmul "
            "attention or, on packed rows past its budget, per-document mem-efficient attention, the rest on SDPA."
        )
    return SDPA_FLEX_SLIDING


def flex_sliding_enabled() -> bool:
    return env_flag("HALO_FLEX_SLIDING", True)


def resolve_flex_sliding_attn_implementation(model_config, attn_implementation: str) -> str:
    """Taken where the run resolved to ``sdpa`` on CUDA for a model with sliding-window layers or a head wider than
    flash runs. Plain SDPA stays for a model whose every call carries what these kernels are not given (GptOss's sinks,
    Gemma 2's softcap), a class transformers does not declare backend-compatible (Inkling, whose calls carry a dense
    relative bias) and remote code, whose attention need not dispatch through the registry."""
    if (
        attn_implementation != "sdpa"
        or not torch.cuda.is_available()
        or not flex_sliding_enabled()
        or uses_gpt_oss_sinks(model_config)
        or has_attention_logit_softcap(model_config)
    ):
        return attn_implementation
    model_class = declared_model_class(model_config)
    if (
        model_class is None
        or not model_class.is_backend_compatible()
        or not (has_sliding_window_layers(model_config) or has_head_dim_beyond_flash(model_config))
    ):
        return attn_implementation
    return register_flex_sliding_attention()


def flex_attention_calls(model: torch.nn.Module) -> set[AttentionCall]:
    """The call arguments the compiled kernel's guards key on."""
    return {call for call in attention_calls(model) if _flex_runs(call)}


def warm_flex_sliding_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the training and forward-only graphs of each masked call, so no rank compiles one mid-run, and record
    the deterministic mode they compiled under. Rank-local; the caller fences it."""
    global _warmed_deterministic
    if effective_attn_implementation(model.config) != SDPA_FLEX_SLIDING:
        return
    calls = flex_attention_calls(model)
    if not calls:  # no graph for a later mode to miss
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.window or 0, _TILE)
        seq = 2 * span + 3  # past the window and a tile, off the tile edge (the padded path)
        positions = torch.arange(seq, device=device)
        document = positions >= span  # two documents
        mask = (positions[None] <= positions[:, None]) & (document[None] == document[:, None])
        if call.window:
            mask &= positions[:, None] - positions[None] < call.window
        batches = (1, 5) if device.type == "cuda" and env_flag("HALO_OPT_BATCHED_SLIDING_FLEX", True) else (1,)
        for batch in batches:
            block_masks = _attention_masks(mask.expand(batch, 1, seq, seq))
            q_shape = (batch, call.heads, seq, call.head_dim)
            k_shape = (batch, call.kv_heads, seq, call.head_dim)
            v_shape = (batch, call.kv_heads, seq, call.v_head_dim)
            for records_grad in (True, False):
                q = torch.zeros(q_shape, device=device, dtype=dtype, requires_grad=records_grad)
                k = torch.zeros(k_shape, device=device, dtype=dtype, requires_grad=records_grad)
                v = torch.zeros(v_shape, device=device, dtype=dtype, requires_grad=records_grad)
                out = _block_sparse_attention(q, k, v, block_masks, call.scaling)
                if records_grad:
                    out.sum().backward()
    _warmed_deterministic = torch.are_deterministic_algorithms_enabled()
    logger.info(
        f"Compiled the {SDPA_FLEX_SLIDING} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def reject_full_determinism_after_warmup(full_determinism: bool) -> None:
    """Call before ``Trainer.__init__`` turns it on. Dynamo guards on the mode, so each rank would recompile at its own
    first long masked call while its peers wait in the next collective."""
    if full_determinism and _warmed_deterministic is False:
        raise ValueError(
            f"full_determinism: true cannot run with the {SDPA_FLEX_SLIDING} attention this model was built with: "
            "its FlexAttention graphs were compiled at load without deterministic mode, which full_determinism "
            "turns on afterwards, so each rank would recompile them at its own first long masked call while its "
            "peers wait in the next collective (a DeepEP dispatch times out). Set HALO_FLEX_SLIDING=0 to build "
            "the model on plain SDPA, or drop full_determinism."
        )
