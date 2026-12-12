"""Share the previous pass's message bank within one Mini text forward."""

import functools
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_cache = ContextVar("inkling2_message_bank", default=None)


@contextmanager
def message_cache():
    token = _cache.set({})
    try:
        yield
    finally:
        _cache.reset(token)


def with_message_cache(forward):
    @functools.wraps(forward)
    def wrapped(self, *args, **kwargs):
        with message_cache():
            return forward(self, *args, **kwargs)

    return wrapped


class _MessageRead(torch.autograd.Function):
    """Give each consumer the original RMS backward and its own cast back to the residual dtype.

    Attaching the shared normalized tensor directly would add all twelve adjoints in fp32 before
    applying RMS backward and rounding once. The reference rounds each contribution separately.
    """

    @staticmethod
    def forward(ctx, block, partial, bank):
        raw, normalized = bank
        ctx.save_for_backward(raw, normalized)
        ctx.input_dtype = partial.dtype
        return normalized.detach()

    @staticmethod
    def backward(ctx, grad):
        raw, normalized = ctx.saved_tensors
        (dx,) = torch.autograd.grad(normalized, raw, grad, retain_graph=True, create_graph=torch.is_grad_enabled())
        dx = dx.to(ctx.input_dtype)
        return dx[..., :-1, :], dx[..., -1, :], None


def message_stack(norm, block, partial, layer_idx):
    cache = _cache.get()
    # This optimization is for the reference's parameter-free RMS on homogeneous residuals.
    if (
        cache is None
        or block.dtype != partial.dtype
        or block.is_inference()
        or partial.is_inference()
        or next(norm.parameters(), None) is not None
    ):
        return norm(torch.cat([block, partial.unsqueeze(-2)], dim=-2).float())

    key = (id(norm), id(block), block._version, id(partial), partial._version, torch.is_grad_enabled())
    if layer_idx == 0 or key != cache.get("key"):
        raw = torch.cat([block, partial.unsqueeze(-2)], dim=-2).float()
        cache.update(key=key, inputs=(norm, block, partial), bank=(raw, norm(raw)), operand=None)
    raw, normalized = cache["bank"]
    if raw.requires_grad and torch.is_grad_enabled():
        normalized = _MessageRead.apply(block, partial, (raw, normalized))
    cache["reader"] = normalized
    return normalized


class _ReaderCast(torch.autograd.Function):
    """Reuse the BF16 bank while retaining both FP32 adjoints of the autocast matmuls."""

    @staticmethod
    def forward(ctx, states, operand):
        return operand.detach(), operand.detach()

    @staticmethod
    def backward(ctx, keys_grad, values_grad):
        return keys_grad.float() + values_grad.float(), None


def _read_stages(states, queries, values=None):
    scores = states @ queries.T
    weights = (scores * states.shape[-1] ** -0.5).softmax(dim=-2)
    return scores, weights, weights.transpose(-1, -2) @ (states if values is None else values)


def scalar_read(states, queries):
    cache = _cache.get()
    device = states.device.type
    if (
        cache is not None
        and cache.get("reader") is states
        and states.dtype == torch.float32
        and device in ("cuda", "cpu")
        and torch.is_autocast_enabled(device)
        and torch.get_autocast_dtype(device) == torch.bfloat16
    ):
        # The twelve readers use the same two input matrices. Sharing a single
        # differentiable cast would instead sum the two gradients in BF16.
        operand = cache["operand"]
        if operand is None:
            operand = cache["operand"] = states.detach().bfloat16()
        if states.requires_grad and torch.is_grad_enabled():
            keys, values = _ReaderCast.apply(states, operand)
        else:
            keys = values = operand
        return _read_stages(keys, queries, values)[2]
    return _read_stages(states, queries)[2]


class _ReaderEdge(torch.autograd.Function):
    """Attach a precomputed message at its visit, in the same graph position as a scalar read."""

    @staticmethod
    def forward(ctx, states, query, message):
        ctx.save_for_backward(states, query)
        device = states.device.type
        ctx.amp = (device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device))
        return message

    @staticmethod
    def backward(ctx, grad):
        states, query = ctx.saved_tensors
        device, enabled, dtype = ctx.amp
        higher_order = torch.is_grad_enabled()
        inputs = [x for x in (states, query) if x.requires_grad]
        with torch.enable_grad(), torch.autocast(device, enabled=enabled, dtype=dtype, cache_enabled=False):
            result = scalar_read(states, query)
        derivatives = iter(torch.autograd.grad(result, inputs, grad, create_graph=higher_order))
        return tuple(next(derivatives) if x.requires_grad else None for x in (states, query)) + (None,)


def _bit_match(a, b):
    return (a.contiguous().view(torch.uint8) == b.contiguous().view(torch.uint8)).all()


def _submit_reader_group(parent, streams, operand, queries):
    # All producers wait for the bank and query table. The parent joins every
    # producer before it consumes a result or releases either input.
    messages = []
    try:
        for stream, q in zip(streams, queries, strict=True):
            stream.wait_stream(parent)
            with torch.cuda.stream(stream):
                message = scalar_read(operand, q.float())
            message.record_stream(parent)
            messages.append(message)
    finally:
        for stream in streams:
            parent.wait_stream(stream)
    return messages


def _graph_reader_group(module, operand, queries):
    # Warm the streams before capture. Each branch records the same native
    # four-query BLAS and softmax operators as a scalar visit. The full-loop
    # graph then submits all branches together without widening either GEMM.
    group = len(queries)
    parent = torch.cuda.current_stream(operand.device)
    capturing = torch.cuda.is_current_stream_capturing()
    pool = getattr(module, "_inkling_reader_streams", None)
    if pool is None or pool[0] != parent or len(pool[1]) != group:
        if capturing:
            return None
        streams = tuple(torch.cuda.Stream(device=operand.device) for _ in range(group))
        admitted = {}
        module._inkling_reader_streams = parent, streams, admitted
    else:
        _, streams, admitted = pool
    layout = (
        operand.shape,
        operand.stride(),
        operand.dtype,
        queries.dtype,
        queries.stride(),
        torch.is_autocast_enabled("cuda"),
        torch.get_autocast_dtype("cuda"),
        torch.get_float32_matmul_precision(),
    )
    decision = admitted.get(layout)
    if decision is False or (capturing and decision is None):
        return None
    messages = _submit_reader_group(parent, streams, operand, queries)
    if decision is None:
        checks = [
            _bit_match(message, scalar_read(operand, q.float())) for message, q in zip(messages, queries, strict=True)
        ]
        admitted[layout] = torch.stack(checks).all().item()
        if not admitted[layout]:
            return None
    return messages


@torch.no_grad()
def _group_messages(module, states, queries, group):
    device = states.device
    # The score bmm broadcasts a single bank with batch stride zero. Cast it
    # before expanding so autocast never allocates one copy per reader.
    operand = states
    if torch.is_autocast_enabled(device.type):
        operand = states.to(torch.get_autocast_dtype(device.type))
    if device.type == "cuda" and getattr(module, "_inkling_wave5_fused", False):
        return _graph_reader_group(module, operand, queries)
    # A failing layout can go straight to scalar. A passing sample cannot
    # certify the BLAS reduction for another bank with the same dimensions.
    signature = (
        device,
        states.shape,
        states.stride(),
        states.dtype,
        queries.dtype,
        group,
        torch.is_autocast_enabled(device.type),
        torch.get_autocast_dtype(device.type),
        torch.get_float32_matmul_precision(),
    )
    rejected = getattr(module, "_inkling_scalar_layouts", None)
    if rejected is None:
        rejected = module._inkling_scalar_layouts = set()
    if signature in rejected:
        return None
    width = states.shape[-1]
    scores = torch.bmm(operand.reshape(1, -1, width).expand(group, -1, -1), queries.float().transpose(1, 2))
    scores = scores.view(group, *states.shape[:-1], 4)
    weights = (scores * width**-0.5).softmax(-2)
    # Place the four rows of each reader alongside each other in the output
    # product. Each token still reduces over precisely its own block axis.
    rows = weights.movedim(0, -2).flatten(-2).transpose(-1, -2)
    result = (rows @ operand).unflatten(-2, (group, 4)).movedim(-3, 0)
    matches = []
    messages = []
    for i, q in enumerate(queries):
        # All readers can reuse the same autocast conversion of the bank, even
        # when their native BLAS algorithms require the four-query geometry.
        ref_scores, ref_weights, ref_result = _read_stages(operand, q.float())
        exact = (
            _bit_match(scores[i], ref_scores) & _bit_match(weights[i], ref_weights) & _bit_match(result[i], ref_result)
        )
        matches.append(exact)
        # Keep selection on device so it also runs on every CUDA graph replay.
        messages.append(torch.where(exact, result[i], ref_result).contiguous())
    capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if not capturing and not torch.stack(matches).all().item():
        rejected.add(signature)
    return messages


def batched_message_read(module, states, query, index, group):
    cache = _cache.get()
    table = module.query
    if (
        cache is None
        or "bank" not in cache
        or cache["bank"][1].data_ptr() != states.data_ptr()
        or states.is_inference()
        or table.is_inference()
        or table.shape != (12, 4, states.size(-1))
        or not isinstance(index, int)
        or not 0 <= index < 12
        or not states.numel()
    ):
        return None
    # The bank key contains both residual versions. Keep the table itself alive
    # alongside the key so a replacement cannot borrow an old object's identity.
    device = states.device.type
    key = (
        cache["key"],
        id(table),
        table._version,
        index // group,
        group,
        torch.is_autocast_enabled(device),
        torch.get_autocast_dtype(device),
    )
    if index % group == 0:
        chunk = _group_messages(module, states, table[index : index + group], group)
        cache["group"] = (key, table, chunk)
    entry = cache.get("group")
    if entry is None or entry[0] != key or entry[2] is None:
        return None
    messages = entry[2]
    message = messages[index % group]
    if message is None:
        return None
    messages[index % group] = None
    return _ReaderEdge.apply(states, query, message.contiguous())
