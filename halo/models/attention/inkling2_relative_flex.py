"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in forward-scoped block masks. A
KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch._dynamo import config as dynamo
from torch._functorch import config as aot
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels import inkling_mini
from halo.models.families.inkling2_trunk import eager_boundary

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

_MINI_ATTENTION_CLASSES = _ATTENTION_CLASSES[2:]

# Backward tiles of the 16-bit head_dim-128 kernels: the defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}


def _kernel_options(query):
    if query.dtype == torch.float32:
        return None
    tile = inkling_mini.options.sm90_tile
    if tile == "stock" or not query.is_cuda or torch.cuda.get_device_capability(query.device) != (9, 0):
        return _KERNEL_OPTIONS
    if tile not in ("64x64", "128x64"):
        raise ValueError("HALO_OPT_INKLING_SM90_TILE must be stock, 64x64 or 128x64")
    m = 64 if tile == "64x64" else 128
    # Backward uses dual tiles for dKV and dQ. For dKV M1 must divide N1,
    # for dQ N2 must divide M2 (PyTorch flex backward template).
    return {"BLOCK_M": m, "BLOCK_N": 64, "BLOCK_M1": 64, "BLOCK_N1": m, "BLOCK_M2": m, "BLOCK_N2": 64}


# FlexAttention's block-sparsity tile.
_TILE = 128
# Keep the sequence dimension in the multi-tile shape family for short inputs.
_MIN_ROW_LENGTH = _TILE + 1

# The row fallback warms one training and one forward-only graph per attention signature.
# A batched call may specialize additional graphs for shared and per-row masks.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[seq]``. One mask function for every call, so the window and an absent
    padding mask are no guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32
    kernel's products round to about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _batch_block_mask(first, valid):
    rows, length = first.shape

    # A single mask plane broadcasts across the real batch. mask_mod still
    # receives the attention batch index when Flex evaluates partial tiles.
    def mask_mod(b, h, q_idx, kv_idx):
        row = 0 if rows == 1 else b
        return (kv_idx <= q_idx) & (kv_idx >= first[row, q_idx]) & (valid[row, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=rows, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _tensor_version(t):
    return None if t is None or t.is_inference() else t._version


def _prefill_bounds(position_ids, padding_mask, window, batch, length):
    first = _first_keys(position_ids, window, batch, length)
    valid = torch.ones_like(first) if padding_mask is None else padding_mask.bool().to(torch.int32).expand(batch, -1)
    return first, valid


def _cached_prefill_bounds(position_ids, mask, window, batch, length):
    # The full-loop replay owns static position/mask tensors. Its warm forward
    # populates these descriptors before capture, and guards their values on replay.
    if (
        not inkling_mini.options.mask_cache
        or position_ids.is_inference()
        or (mask is not None and mask.is_inference())
    ):
        return _prefill_bounds(position_ids, mask, window, batch, length)
    if window is not None and window >= length:
        window = None
    cache = getattr(position_ids, "_inkling2_prefill_bounds", None)
    if cache is None:
        cache = position_ids._inkling2_prefill_bounds = {}
    key = window, batch, length
    versions = position_ids._version, _tensor_version(mask)
    entry = cache.get(key)
    if entry is None or entry[0] is not mask or entry[1] != versions:
        if window is None:
            first, valid = _prefill_bounds(position_ids, mask, None, batch, length)
            bounds = first.contiguous(), valid.contiguous()
        else:
            # Both layer types read the same packed documents and padding.
            first, valid = _cached_prefill_bounds(position_ids, mask, None, batch, length)
            edge = torch.arange(length, device=first.device, dtype=first.dtype) - (window - 1)
            bounds = torch.maximum(first, edge), valid
        cache[key] = (mask, versions, bounds)
    return cache[key][2]


@eager_boundary
def _row_block_masks(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    *,
    batched: bool = False,
    cache_masks: bool = True,
) -> list[BlockMask]:
    """One BlockMask for a batched call, or the per-row masks for the fallback."""
    reusable = (
        cache_masks and not position_ids.is_inference() and (padding_mask is None or not padding_mask.is_inference())
    )
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, {}) if reusable else {}
    if window is not None and window >= length:
        window = None
    key = (window, batch, length, batched)
    versions = (_tensor_version(position_ids), _tensor_version(padding_mask))
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask and entry[1] == versions:
        return entry[2]

    # A broadcast position row without padding gives every row the same read-only mask.
    mask_rows = 1 if position_ids.shape[0] == 1 and padding_mask is None and batch > 0 else batch
    resolve = _cached_prefill_bounds if reusable else _prefill_bounds
    first, valid = resolve(position_ids, padding_mask, window, mask_rows, length)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(mask_rows, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    if batched:
        block_masks = [_batch_block_mask(first, valid)]
    else:
        block_masks = [
            _row_block_mask(row_first.clone(), row_valid.clone())
            for row_first, row_valid in zip(first, valid, strict=True)
        ]
        if mask_rows != batch:
            block_masks *= batch
    if reusable:
        cache[key] = (padding_mask, versions, block_masks)
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    return block_masks


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    mini = isinstance(module, _MINI_ATTENTION_CLASSES)
    if (
        mini
        and inkling_mini.options.w6_attention
        and getattr(module, "_inkling_wave5_fused", False)
        and query.is_cuda
        and torch.cuda.get_device_capability(query.device) == (9, 0)
        and query.dtype == key.dtype == value.dtype == torch.bfloat16
        and key.shape == value.shape
        and query.shape[3] == key.shape[3] == 128
        and key.shape[0] == batch
        and query.shape[1] % key.shape[1] == 0
        and sinks.ndim == 4
        and sinks.shape[-1] == 1
        and 0 < length <= 32768
        and extent > 0
        and (sliding_window is None or sliding_window > 0)
    ):
        from halo.kernels.inkling_sink_attention import sink_attention  # noqa: PLC0415

        first, valid = _cached_prefill_bounds(
            position_ids,
            attention_mask,
            sliding_window,
            batch,
            length,
        )
        if inkling_mini.options.w7_attn_tile:
            inkling_mini.count_dispatch(module, "w7_attn_tile")
        inkling_mini.count_dispatch(module, "sink_attention")
        return sink_attention(query, key, value, position_bias, sinks, first, valid, scaling, sliding_window), None
    batched = inkling_mini.options.batch_flex and batch > 1 and mini
    block_masks = _row_block_masks(
        position_ids,
        attention_mask,
        sliding_window,
        batch,
        length,
        batched=batched,
        cache_masks=inkling_mini.options.mask_cache,
    )
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value))
        # Padded in the layout the relative-logits patch emits, a transposed [batch, q_len, heads, rel_extent].
        position_bias = torch.nn.functional.pad(position_bias.transpose(1, 2), (0, 0, 0, 0, 0, padding)).transpose(
            1, 2
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    options = _kernel_options(query) if mini else (None if query.dtype == torch.float32 else _KERNEL_OPTIONS)

    def attend(q, k, v, bias, mask):
        out, aux = _compiled_flex(
            q,
            k,
            v,
            score_mod=_relative_score_mod(bias),
            block_mask=mask,
            scale=scaling,
            enable_gqa=k.shape[1] != q.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options=options,
        )
        return out, aux.lse

    with ExitStack() as scope:
        scope.enter_context(torch.set_grad_enabled(records_grad))
        scope.enter_context(torch.autocast(query.device.type, enabled=False))
        if mini and query.is_cuda and inkling_mini.options.loop_graph:
            # Row/batch masks, attention signatures, grad mode and sequence shapes
            # share one Dynamo code cache. Never silently build a dense S x S reference.

            scope.enter_context(
                dynamo.patch(recompile_limit=max(32, dynamo.recompile_limit), fail_on_recompile_limit_hit=True)
            )
            if batched:
                # In the pinned build, serializing this Flex graph can dispatch a
                # real CUDA storage copy under FakeTensorMode. Keep the compiled
                # callable and the lower-level Inductor cache for these signatures.
                scope.enter_context(aot.patch(enable_autograd_cache=False, enable_remote_autograd_cache=False))
        if batched or batch == 1:
            out, lse = attend(query, key, value, position_bias, block_masks[0])
        else:
            pairs = [
                attend(*rows)
                for rows in zip(
                    query.split(1), key.split(1), value.split(1), position_bias.split(1), block_masks, strict=True
                )
            ]
            out, lse = (torch.cat(parts) for parts in zip(*pairs, strict=True))
    out, lse = out[:, :, :length], lse[:, :, :length]
    return _apply_sink(out, lse, sinks), None


def _apply_sink(out, lse, sinks):
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)
    return out.transpose(1, 2).contiguous()


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> dict[_WarmupCall, torch.nn.Module]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        ): module
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graph and, per attention signature of the model, the training and forward-only graphs,
    so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        layouts = [(1, False)]
        if inkling_mini.options.batch_flex and isinstance(calls[call], _MINI_ATTENTION_CLASSES):
            layouts.extend(((3, False), (3, True)))
        for batch, per_row in layouts:
            positions = position_ids.expand(batch, -1).contiguous() if per_row else position_ids
            mask = torch.ones_like(positions) if per_row else None
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    calls[call],
                    zeros(batch, call.heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    mask,
                    call.scaling,
                    # Laid out as the relative-logits patch emits it: the compiled graph guards on the strides.
                    position_bias=zeros(batch, seq, call.heads, call.extent).transpose(1, 2),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=positions,
                    sliding_window=None,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only)"
    )
