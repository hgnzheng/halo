"""Residual bank lifetimes in the fixed-depth Mini training trunk."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from halo.kernels import inkling_mini
from halo.kernels.inkling_residual import block_inverse, copy_residual_prefix, residual_read

_messages = ContextVar("inkling_pass_messages", default=None)
_cast_norms = ContextVar("inkling_single_consumer_norms", default=())


def rms_destination(module, source):
    if (
        source.dtype == torch.float32
        and module in _cast_norms.get()
        and not (
            module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
        )
    ):
        return torch.bfloat16
    return source.dtype


def decoder_casts(layer, dtype, *, has_messages=False):
    if dtype != torch.bfloat16:
        return ()
    names = ("post_attention_layernorm", "q_input_layernorm", "k_input_layernorm", "v_input_layernorm")
    # The first sliding pass fans out one norm to three separate casts.
    # With messages each gated input has its own norm call and a single cast.
    if (
        has_messages
        and type(layer).__name__ == "Inkling2LoopSlidingLoopDecoderLayer"
        and not getattr(layer.input_layernorm, "_inkling_use_quack", False)
    ):
        names += ("input_layernorm",)
    return tuple(getattr(layer, name) for name in names if hasattr(layer, name))


_gate_norms = ContextVar("inkling_gate_norms", default=None)


def gate_consumer(gate):
    layer = _gate_norms.get()
    if layer is None:
        return None
    if gate is layer.mlp_message_gate:
        return layer.post_attention_layernorm
    for name in ("q", "k", "v"):
        if gate is getattr(layer, name + "_message_gate"):
            return getattr(layer, name + "_input_layernorm", getattr(layer, "input_layernorm", None))
    return None


_inverse = ContextVar("inkling_layer_inverse", default=None)


@contextmanager
def message_pass():
    token = _messages.set({})
    try:
        yield
    finally:
        _messages.reset(token)


@contextmanager
def layer_inverses(entries, casts=(), decoder=None):
    token = _inverse.set(entries)
    norm_token = _cast_norms.set(casts)
    gate_token = _gate_norms.set(decoder)
    try:
        yield
    finally:
        _gate_norms.reset(gate_token)
        _cast_norms.reset(norm_token)
        _inverse.reset(token)


def read_residual(module, block, partial, queries):
    inkling_mini.count_dispatch(module, f"residual_q{queries.shape[0]}")
    inverse = normalized = None
    entries = _inverse.get()
    if entries is not None:
        eps, views = entries
        if module.norm.eps == eps:
            inverse, normalized = views.get(module, (None, None))
    return residual_read(block, partial, queries, module.norm.eps, inverse, normalized)


def read_messages(module, block, partial, index, batch_queries):
    cache = _messages.get()
    table = module.query
    if not batch_queries or cache is None or table.shape != (12, 4, partial.shape[-1]):
        return read_residual(module, block, partial, table[index])
    # Keep strong references alongside the versions. A pass restarts at layer zero.
    versions = (block._version, partial._version, table._version, torch.is_grad_enabled())
    if (
        index == 0
        or cache.get("block") is not block
        or cache.get("partial") is not partial
        or cache.get("query") is not table
        or cache["versions"] != versions
    ):
        values = read_residual(module, block, partial, table.flatten(0, 1))
        # A single unbind gives autograd one stack of message adjoints in backward.
        cache.update(
            block=block,
            partial=partial,
            query=table,
            versions=versions,
            messages=values.unflatten(-2, (12, 4)).unbind(-3),
        )
    return cache["messages"][index]


def cached_block_trunk(
    text,
    embeddings,
    masks,
    positions,
    get_distance,
    *,
    cache_values=True,
    cache_inverse=True,
    checkpoint_messages=False,
):
    """Normalize each completed block once and pass the cached rows through the original checkpoint calls.

    Each branch copies the pre-loop prefix and appends to a fresh suffix.
    Checkpoint recomputation reads the same immutable rows as the original forward.
    """
    config = text.config
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    eps = text.final_input.norm.eps
    hidden = embeddings
    block = embeddings.new_empty((*hidden.shape[:-1], 0, hidden.shape[-1]))
    capacity = sum(int(layer.is_block_boundary) for layer in text.layers)
    factors = embeddings.new_empty((*hidden.shape[:-1], capacity), dtype=torch.float32) if cache_inverse else None
    values = (
        embeddings.new_empty((*factors.shape, hidden.shape[-1]), dtype=torch.float32)
        if cache_values and cache_inverse
        else None
    )

    def bank_view(section):
        return factors[..., section], values[..., section, :] if values is not None else None

    # Both uncached masks use the same square, zero-stride distance descriptor.
    distance = get_distance(embeddings, None, False)

    def visit(layer, *inputs, offset=None, reader=None):
        nonlocal hidden, block
        count = block.shape[-2]
        after = count + int(layer.is_block_boundary)
        if cache_inverse and layer.is_block_boundary:
            inverse, normalized = bank_view(slice(count, after))
            inkling_mini.count_dispatch(text.final_input, "block_cache_append")
            block_inverse(hidden.unsqueeze(-2), eps, out=inverse, values_out=normalized)
        kwargs = {"cache_offset": offset} if offset is not None else {}
        if cache_inverse:
            views = {layer.attention_input: bank_view(slice(count)), layer.mlp_input: bank_view(slice(after))}
            kwargs["_inkling_layer_inverses"] = (eps, views)
        if reader is not None:
            kwargs["_inkling_reader"] = reader
        updated = layer(
            hidden,
            block,
            *inputs,
            attention_mask=masks[layer.attention_type],
            relative_distance=distance,
            conv_mask=masks["linear_attention"],
            cache=None,
            position_ids=positions,
            **kwargs,
        )
        if layer.is_block_boundary:
            block = torch.cat((block, hidden.unsqueeze(-2)), dim=-2)
        hidden = updated

    for layer in text.layers[:start]:
        visit(layer)
    prefix, initial = block, hidden
    prefix_slice = slice(prefix.shape[-2])
    prefix_factors, prefix_values = factors, values
    for layer in text.layers[start:end]:
        visit(layer)
    for loop in range(1, config.loop_num_passes):
        first = prefix.shape[-2] + 1
        previous = block[..., first:, :]
        previous_hidden = hidden
        previous_view = bank_view(slice(first, block.shape[-2])) if cache_inverse else None
        hidden, block = initial, prefix
        if cache_inverse:
            factors = torch.empty_like(factors)
        # Each branch writes its own suffix once. Copy only the common prefix.
        if values is not None:
            values = torch.empty_like(values)
            copy_residual_prefix(prefix_factors, prefix_values, factors, values, prefix.shape[-2])
        elif cache_inverse:
            factors[..., prefix_slice].copy_(prefix_factors[..., prefix_slice])
        offset = len(text.layers) + (loop - 1) * (end - start) - start
        for index, layer in enumerate(text.layers[start:end]):
            if checkpoint_messages:
                # The two source tensors are shared by all twelve readers. A checkpoint
                # can reconstruct its four messages without retaining the 48-wide output.
                visit(layer, previous, previous_hidden, offset=offset, reader=(text.message_input, index))
            else:
                with layer_inverses((eps, {text.message_input: previous_view})):
                    messages = text.message_input(previous, previous_hidden, index)
                visit(layer, messages, offset=offset)
    for layer in text.layers[end:]:
        visit(layer)
    entries = (eps, {text.final_input: bank_view(slice(block.shape[-2]))}) if cache_inverse else None
    with layer_inverses(entries):
        final = text.final_input(block, hidden)[0]
    return text.norm(final).to(embeddings.dtype)
