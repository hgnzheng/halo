"""Capture-time policy for the deterministic, reentrant Inkling Mini decoder."""

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from functools import partial, wraps

import torch
from torch.utils.checkpoint import checkpoint

from halo.kernels.inkling_projection_cache import projection_frame
from halo.kernels.inkling_retention import measure_region, measuring

_VISITS = [*range(6), *(list(range(6, 18)) * 3), *range(18, 24)]


def visit_budget(requested, tokens, headroom, policy="visits"):
    """Initial estimate, capped in bytes after the eager warmup. Capture can retry smaller plans."""
    if tokens <= 0 or not 0 <= requested <= len(_VISITS):
        raise ValueError("expected positive token count and a visit cap from 0 to 48")
    # Includes top-8 routed SwiGLU, attention, residual and adapter activations.
    # Allow extra room for allocator fragmentation, the optimizer and graph-private temporaries.
    bytes_per_token = 8 * (2304 + 2304) * 2 if policy == "experts" else 192 * 1024
    if policy == "gate":
        bytes_per_token = 8 * 2304 * 2
    return min(requested, max(0, headroom) // (tokens * bytes_per_token))


# This scope is read only by the synchronous forward of a retained visit.
# Checkpoint backward calls the bound expert function directly on autograd's thread.
_checkpoint_experts = ContextVar("inkling_checkpoint_experts", default=False)


def checkpoint_expert_region(compute, tokens, ids, weights):
    policy = _checkpoint_experts.get()
    if policy:
        run = compute
        if policy is not True:
            # Each reentrant call owns its saved gate projection, including repeated trunk visits.
            gate_only, expected = policy
            outputs = {}

            def run(*args):
                with projection_frame(outputs, torch.is_grad_enabled(), gate_only, expected):
                    return compute(*args)

        return checkpoint(run, tokens, ids, weights, use_reentrant=True, preserve_rng_state=False)
    if measuring():
        with measure_region("region"):
            return compute(tokens, ids, weights)
    return compute(tokens, ids, weights)


def supports_bf16_regions(layers):
    """Require two frozen BF16 grouped products per call, with Mini's square gate/up projection."""
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        if (
            type(mlp).__name__ != "EPInkling2LoopMoELayer"
            or "_compute_experts_grouped" in vars(mlp)
            or mlp.ep_size != 1
            or mlp.expert_tp_size != 1
            or not mlp._use_grouped_mm
            or mlp.has_frozen_banks
            or mlp.has_expert_lora
            or (mlp._lowp and mlp._lowp.enabled)
            or getattr(mlp, "_halo_fp8_experts", None) is not None
        ):
            return False
        gate, down = mlp.gate_up_proj, mlp.down_proj
        if any(
            type(w) is not torch.nn.Parameter or w.requires_grad or w.dtype != torch.bfloat16 or w.ndim != 3
            for w in (gate, down)
        ):
            return False
        experts, hidden, width = gate.shape
        if width != hidden or down.shape != (experts, hidden // 2, hidden) or hidden % 2:
            return False
    return bool(len(layers))


def _bf16_region(grouped):
    # Keep route selection and expert-load accounting outside the nested checkpoint.
    @wraps(grouped)
    def region(tokens, experts, weights, output_dtype, *, recv_counts):
        compute = partial(grouped, output_dtype=output_dtype, recv_counts=recv_counts)
        return checkpoint_expert_region(compute, tokens, experts, weights)

    return region


class _RetainedVisit(torch.autograd.Function):
    """Keep this visit's tape, preserving reentrant accumulation order for shared BF16 adapters."""

    @staticmethod
    def forward(ctx, body, *args):
        inputs = tuple(a.detach().requires_grad_(a.requires_grad) if torch.is_tensor(a) else a for a in args)
        with torch.enable_grad():
            output = body(*inputs)
        # The outer graph only sees the boundary. The private tape stops at positional
        # inputs exactly where reentrant checkpoint would detach them during recompute.
        ctx.inputs = inputs
        ctx.output = output
        return output.detach()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        torch.autograd.backward(ctx.output, dy)
        return None, *(a.grad if torch.is_tensor(a) else None for a in ctx.inputs)


def visit_plan(layers, retain):
    """Spread the requested retained visits over the unrolled call sequence."""
    enabled = [v for v, i in enumerate(_VISITS) if layers[i].gradient_checkpointing]
    direct = set(range(len(_VISITS))) - set(enabled)
    count = min(len(enabled), max(0, retain - len(direct)))
    return direct | {enabled[j * len(enabled) // count] for j in range(count)}


@contextmanager
def _visit_order(
    layers, skip=(), memo=(), *, selective=(), gate_only=False, expected=None, tape_modes=None, profile=None
):
    """Instrument actual forward calls, including layers already running without checkpointing."""
    seen = ([], [])
    with ExitStack() as restore:
        if (profile is not None or selective) and supports_bf16_regions(layers):
            for layer in layers:
                mlp = layer.mlp
                mlp._compute_experts_grouped = _bf16_region(mlp._compute_experts_grouped)
                restore.callback(delattr, mlp, "_compute_experts_grouped")
        for i, layer in enumerate(layers):
            if not layer.training:
                raise ValueError("graph construction needs training layers")
            if not layer.gradient_checkpointing:
                hook = layer.register_forward_pre_hook(lambda module, args, i=i: seen[0].append(i))
                restore.callback(hook.remove)
                continue
            original = layer._gradient_checkpointing_func

            def dispatch(body, *args, _i=i, _original=original, **kwargs):
                visit = len(seen[0])
                seen[0].append(_i)
                mode = (tape_modes or {}).get(visit)
                gate = gate_only if mode is None else mode in ("gate", "hybrid")
                products = expected if mode is None else (1 if gate else 2)
                if visit in skip:
                    # Hugging Face binds layer kwargs in body. Checkpoint options are
                    # bound in _original, and are irrelevant for a retained visit.
                    if kwargs:
                        raise ValueError("expected checkpoint options bound before graph construction")
                    if visit in selective:
                        token = _checkpoint_experts.set((gate, products) if visit in memo else True)
                        try:
                            return _RetainedVisit.apply(body, *args)
                        finally:
                            _checkpoint_experts.reset(token)
                    return _RetainedVisit.apply(body, *args)

                # A distinct closure per checkpoint, including all three uses of a tied layer.
                outputs = {} if visit in memo else None

                def counted(*a, **kw):
                    if torch.is_grad_enabled():
                        seen[1].append(_i)
                    scope = (
                        projection_frame(outputs, torch.is_grad_enabled(), gate, products)
                        if outputs is not None
                        else nullcontext()
                    )
                    timing = profile.visit(visit) if profile is not None and torch.is_grad_enabled() else nullcontext()
                    with scope, timing:
                        return body(*a, **kw)

                return _original(counted, *args, **kwargs)

            layer._gradient_checkpointing_func = dispatch
            restore.callback(setattr, layer, "_gradient_checkpointing_func", original)
        yield seen


def _verify_visits(seen, skip=()):
    expected = [_VISITS[v] for v in range(len(_VISITS)) if v not in skip]
    if seen[0] != _VISITS or sorted(seen[1]) != sorted(expected):
        raise RuntimeError(f"unexpected decoder execution during graph construction: {seen}")
