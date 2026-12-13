"""BF16 shared GeGLU graphs and optional row-scaled E4M3 projections for Gemma."""

from functools import lru_cache, partial

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, _glu_backward, _glu_forward, fused_glu_enabled
from halo.kernels.gemma4_graph import DenseGraphPool
from halo.kernels.gemma4_perf import nvtx_range
from halo.kernels.lowp.linear import is_dtensor
from halo.runtime.device_caps import BF16_TARGETS, capability

_GEGLU = GluCombine.gelu_tanh()
dense_executions = {"fp8_forward": 0, "graph_forward": 0, "parallel_forward": 0}


@triton.jit
def _quantize_rows(X, Q, Scale, K: tl.constexpr, SM: tl.constexpr, SK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * SM + cols * SK, mask=cols < K, other=0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax == 0.0, 1.0, tl.maximum(amax / 448.0, 1.1754943508222875e-38))
    # Preserve bad inputs for the loss/gradient checks, including an infinite amax.
    q = tl.clamp(tl.div_rn(x, scale), -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    tl.store(Q + row * K + cols, q, mask=cols < K)
    tl.store(Scale + row, scale)


def _rows(x):
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    _quantize_rows[(m,)](x, q, scale, k, *x.stride(), triton.next_power_of_2(k))
    return q, scale


def _fp8_nt(x, weight):
    a, sa = _rows(x)
    b, sb = _rows(weight)
    return torch._scaled_mm(a, b.T, scale_a=sa, scale_b=sb.T, out_dtype=torch.bfloat16, use_fast_accum=False)


def _bf16_nt(x, weight):
    return F.linear(x, weight)


def _fp8_forward(x, weight):
    return (_fp8_nt(x, weight),)


def _bf16_forward(x, weight):
    return (_bf16_nt(x, weight),)


def _bf16_backward(dy, x, weight):
    return dy @ weight, dy.T @ x


def _fp8_backward(dy, x, weight):
    # Per-token scales serve dgrad. Wgrad quantizes along tokens, the reduction axis.
    return _fp8_nt(dy, weight.T), _fp8_nt(dy.T, x.T)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, fp8, fp8_grad, graphs):
        flat = x.reshape(-1, x.shape[-1])
        op = _fp8_forward if fp8 else _bf16_forward
        if graphs is None:
            (y,) = op(flat, weight)
        else:
            previous = graphs.replays
            (y,) = graphs.run(op, flat, weight)
            dense_executions["graph_forward"] += graphs.replays - previous
        ctx.save_for_backward(x, weight)
        ctx.graphs = graphs
        ctx.fp8_grad = fp8_grad
        return y.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        dy = dy.reshape(-1, weight.shape[0])
        flat = x.reshape(-1, x.shape[-1])
        need_x, need_w = ctx.needs_input_grad[:2]
        if need_x and need_w:
            op = _fp8_backward if ctx.fp8_grad else _bf16_backward
            if ctx.graphs is None:
                dx, dw = op(dy, flat, weight)
            else:
                dx, dw = ctx.graphs.run(op, dy, flat, weight)
        else:
            product = _fp8_nt if ctx.fp8_grad else _bf16_nt
            dx = product(dy, weight.T) if need_x else None
            dw = product(dy.T, flat.T) if need_w else None
        return dx.view_as(x) if dx is not None else None, dw, None, None, None


def _hopper(device):
    return capability(device) == (9, 0)


class GemmaDenseLinear(nn.Linear):
    """A text projection with the original parameters, hooks and checkpoint keys."""

    checkpoint_scope = None

    def forward(self, input):
        scope = self.checkpoint_scope() if self.checkpoint_scope is not None else None
        training_pass = torch.is_grad_enabled() or (scope is not None and scope.grad_enabled)
        if not self.training or not training_pass or not input.is_cuda:
            return super().forward(input)
        if is_dtensor(input) or is_dtensor(self.weight):
            return super().forward(input)
        if not _hopper(input.device):
            return super().forward(input)
        pool = self.graph_pool.for_shape(input.shape) if self.graph_pool is not None else None
        if pool is None and not self.fp8:
            return super().forward(input)
        if input.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
            raise ValueError("Gemma dense FP8/graph execution requires BF16 activations and unsharded weights")
        if not input.numel() or min(self.weight.shape) == 0:
            return super().forward(input)
        # cuBLASLt's FP8 NT path requires aligned K and N. Wgrad also contracts over the token count.
        if self.fp8 and any(size % 16 for size in self.weight.shape):
            return super().forward(input)
        rows = input.numel() // input.shape[-1]
        fp8_grad = self.fp8_grad and rows % 16 == 0 and rows <= 65536
        out = _Projection.apply(input, self.weight, self.fp8, fp8_grad, pool)
        if self.fp8:
            dense_executions["fp8_forward"] += 1
        return out if self.bias is None else out + self.bias


def _mlp_forward(x, gate, up, down, *, live=None):
    # Preserve both GEMM shapes and their rounding. The two projections
    # share one allocation, with no cat or split-gradient copies.
    gu = x.new_empty((2, x.shape[0], gate.shape[0])) if live is None else live[1]
    torch.mm(x, gate.T, out=gu[0])
    torch.mm(x, up.T, out=gu[1])
    act = _glu_forward(gu[0], gu[1], _GEGLU)
    if live is not None:
        torch.mm(act, down.T, out=live[0])
        return live
    return F.linear(act, down), gu


def _mlp_backward(dy, x, gate, up, down, gu):
    da = dy @ down
    dg = torch.empty_like(gu)
    act = torch.empty_like(da)
    _glu_backward(gu[0], gu[1], da, dg[0], dg[1], _GEGLU, act=act)
    dx = dg[1] @ up
    dx.add_(dg[0] @ gate)
    return dx, dg[0].T @ x, dg[1].T @ x, dy.T @ act


class _SharedGeGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, down, pool, dense_stream=None):
        previous = pool.replays
        flat = x.reshape(-1, gate.shape[1])
        if dense_stream is None:
            y, gu = pool.run(_mlp_forward, flat, gate, up, down)
        else:
            # Keep the autograd node on the caller's stream. FSDP consumes and frees the
            # parameter gradients there. The decoder joins the forward before the residual.
            current = torch.cuda.current_stream(x.device)
            # Allocate both long-lived outputs on the consumer and pin them to dense_stream
            # so checkpointed no_grad passes cannot recycle gu before dense_stream finishes.
            live = (torch.empty_like(flat), x.new_empty((2, flat.size(0), gate.size(0))))
            dense_stream.wait_stream(current)
            for tensor in live:
                tensor.record_stream(dense_stream)
            try:
                with torch.cuda.stream(dense_stream):
                    y, gu = pool.run(_mlp_forward, flat, gate, up, down, live=live)
            except BaseException:
                current.wait_stream(dense_stream)
                raise
            dense_executions["parallel_forward"] += 1
        dense_executions["graph_forward"] += pool.replays - previous
        counts = getattr(pool, "counts", None)
        if counts is not None:
            counts["dense_forward"] += 1
            counts["parallel_forward"] += int(dense_stream is not None)
            counts["graph_forward"] += pool.replays - previous
        ctx.save_for_backward(flat, gate, up, down, gu)
        ctx.pool = pool
        ctx.side = dense_stream
        ctx.event = None
        return y.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        inputs = dy.reshape(-1, dy.shape[-1]), *ctx.saved_tensors
        event, ctx.event = ctx.event, None
        dx, dg, du, dd = ctx.pool.run(_mlp_backward, *inputs, event=event)
        return dx.view_as(dy), dg, du, dd, None, None


def start_dense_backward(dense, grad):
    """Only the fused residual consumes this projection. Its first gradient is the complete dense seed."""
    node = dense.grad_fn
    if (
        isinstance(node, _SharedGeGLU._backward_cls)
        and node.side is not None
        and not torch._C._autograd._get_current_graph_task_keep_graph()
    ):
        node.event = node.pool.start_backward(_mlp_backward, node.side, grad.flatten(0, 1), *node.saved_tensors)


def _plain_projection(layer):
    return (
        type(layer) is nn.Linear
        and layer.bias is None
        and "forward" not in vars(layer)
        and not layer._forward_hooks
        and not layer._forward_pre_hooks
        and not layer._backward_hooks
        and not layer._backward_pre_hooks
    )


@nvtx_range("gemma4/dense_mlp")
def _graph_mlp(module, original, pool, checkpoint_scope, x, *, dense_stream=None):
    if not module.training or not x.is_cuda or x.dtype != torch.bfloat16 or is_dtensor(x):
        return original(x)
    if not torch.is_grad_enabled():
        scope = checkpoint_scope() if checkpoint_scope is not None else None
        if scope is None or not scope.grad_enabled:
            return original(x)
    if torch.compiler.is_compiling() or capability(x.device) not in BF16_TARGETS:
        return original(x)
    # A pressure decision can change between forward and non-reentrant replay.
    # Keep the same saved tensor layout even when the pool starts running eagerly.
    pool.for_shape(x.shape)
    if not pool.supports_shape(x.shape, pool.byte_budget):
        return original(x)
    # Recheck hooks, adapters and unsharded weights after training setup.
    layers = (module.gate_proj, module.up_proj, module.down_proj)
    hooks = nn.modules.module
    if (
        hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
        or getattr(module, "_halo_glu_mul", None) != _GEGLU
        or not all(map(_plain_projection, layers))
    ):
        return original(x)
    weights = tuple(layer.weight for layer in layers)
    if any(is_dtensor(w) or w.dtype != x.dtype or not w.requires_grad for w in weights):
        return original(x)
    return _SharedGeGLU.apply(x, *weights, pool, dense_stream)


@lru_cache
def _dense_stream(device):
    return torch.cuda.Stream(device=device)


def gemma_dense_stream(module, x):
    """Use a single stream per device so equal dense shapes can share a captured graph."""
    if (
        isinstance(module.forward, partial)
        and module.forward.func is _graph_mlp
        and x.is_contiguous()
        and module._halo_graph_pool.admits(x.shape)
        and not torch.cuda.is_current_stream_capturing()
    ):
        return _dense_stream(x.device)
    return None


def install_gemma_dense(layers, checkpoint_scope=None, *, graphs_enabled=True):
    """Return the number of shared GeGLU blocks or opt-in FP8 projections installed."""
    fp8 = capability() == (9, 0) and env_flag("HALO_OPT_GEMMA4_DENSE_FP8", env_flag("HALO_GEMMA4_FP8"))
    use_graphs = graphs_enabled and env_flag("HALO_OPT_GEMMA4_GRAPH", True)
    if not (fp8 or use_graphs):
        return 0
    fp8_grad = fp8 and env_flag("HALO_OPT_GEMMA4_DENSE_FP8_GRAD")
    pool = DenseGraphPool() if use_graphs else None
    count = 0
    for layer in layers:
        if not fp8:
            module = layer.mlp
            if (
                fused_glu_enabled()
                and getattr(module, "_halo_glu_mul", None) == _GEGLU
                and not hasattr(module, "_halo_graph_pool")
                and all(_plain_projection(proj) for proj in (module.gate_proj, module.up_proj, module.down_proj))
            ):
                module._halo_graph_pool = pool
                module.forward = partial(_graph_mlp, module, module.forward, pool, checkpoint_scope)
                count += 1
            continue
        for parent, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                projection = getattr(parent, name, None)
                if type(projection) is nn.Linear and "forward" not in vars(projection):
                    projection.__class__ = GemmaDenseLinear
                    projection.checkpoint_scope = checkpoint_scope
                    projection.fp8 = fp8
                    projection.fp8_grad = fp8_grad
                    projection.graph_pool = pool
                    count += 1
    return count
