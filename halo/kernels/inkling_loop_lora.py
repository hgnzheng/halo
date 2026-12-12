"""Compute three separate rank-16 weight gradients in one launch per adapter matrix."""

from contextlib import ExitStack, contextmanager

import torch
import triton
import triton.language as tl

from halo.kernels.inkling_projection_cache import ProjectionCacheError
from halo.kernels.inkling_trunk import LoraAdd


@triton.jit
def _product(L, R, col, N: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    # Each visit uses the original token reduction dimension and rounds once to BF16.
    rank = tl.arange(0, 16)
    acc = tl.full((16, BLOCK), 0.0, tl.float32)
    for k in range(0, N, 32):
        row = (k + tl.arange(0, 32)).to(tl.int64)
        left = tl.load(L + rank[:, None] + row[None, :] * 16)
        right = tl.load(R + row[:, None] * D + col[None, :], col[None, :] < D, 0)
        acc = tl.dot(left, right, acc)
    return acc.to(tl.bfloat16)


@triton.jit
def _three_grad(
    L0, R0, L1, R1, L2, R2, OUT, N: tl.constexpr, D: tl.constexpr, TRANSPOSE: tl.constexpr, BLOCK: tl.constexpr
):
    col = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    g0 = _product(L0, R0, col, N, D, BLOCK)
    g1 = _product(L1, R1, col, N, D, BLOCK)
    g2 = _product(L2, R2, col, N, D, BLOCK)
    # Preserve the two BF16 additions in actual backward encounter order.
    total = (g0.to(tl.float32) + g1.to(tl.float32)).to(tl.bfloat16)
    total = total.to(tl.float32) + g2.to(tl.float32)
    rank = tl.arange(0, 16)
    index = rank[:, None] + col[None, :] * 16 if TRANSPOSE else rank[:, None] * D + col[None, :]
    tl.store(OUT + index, total, col[None, :] < D)


def _reduce(pairs, transpose):
    left, right = pairs[0]
    n, d = left.numel() // 16, right.size(-1)
    if (
        n % 32
        or n == 0
        or any(
            (lhs.shape, rhs.shape) != (left.shape, right.shape)
            or rhs.numel() != n * d
            or lhs.size(-1) != 16
            or lhs.dtype != torch.bfloat16
            or rhs.dtype != torch.bfloat16
            or lhs.device != left.device
            or rhs.device != left.device
            for lhs, rhs in pairs
        )
    ):
        raise ProjectionCacheError("incompatible rank-16 operands across repeated visits")
    if not left.is_cuda:
        # Reference path for ordered reduction and reentrant autograd tests.
        products = [lhs.reshape(n, 16).T @ rhs.reshape(n, d) for lhs, rhs in pairs]
        result = (products[0] + products[1]) + products[2]
        return result.T.contiguous() if transpose else result
    out = left.new_empty((d, 16) if transpose else (16, d))
    inputs = [x.contiguous() for pair in pairs for x in pair]
    _three_grad[(triton.cdiv(d, 16),)](*inputs, out, n, d, transpose, 16, num_warps=1, enable_fp_fusion=False)
    return out


class LoopGradients:
    """One queue per physical projection, scoped to a single graph construction."""

    def __init__(self):
        self.pending = []
        self.calls = 0

    def collect(self, x, low, dy, dz):
        if self.calls >= 3:
            raise ProjectionCacheError("expected three uses of a repeated adapter")
        self.calls += 1
        self.pending.append((x, low, dy, dz))
        if self.calls < 3:
            return None, None
        da = _reduce([(dz, x) for x, _, _, dz in self.pending], False)
        db = _reduce([(low, dy) for _, low, dy, _ in self.pending], True)
        self.pending.clear()
        return da, db


class LoopLoRA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, base, x, low, a, b, scale, queue):
        ctx.save_for_backward(x, low, a, b)
        ctx.scale, ctx.queue = scale, queue
        if not base.is_cuda:
            return base + torch.nn.functional.linear(low, b) * scale
        return LoraAdd.apply(base, low, b, scale)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, low, a, b = ctx.saved_tensors
        dy = grad * ctx.scale
        dz = dy @ b
        da, db = ctx.queue.collect(x, low, dy, dz)
        return grad, dz @ a, None, da, db, None, None


def loop_candidates(layers, tokens, spare):
    """Charge even the first two backward contributions and temporary contiguous copies."""
    if tokens <= 0 or tokens % 32 or len(layers) != 24:
        return ()
    selected = []
    need = 256 << 20
    for i in range(6, 18):
        for name in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            module = getattr(layers[i].self_attn, name).linear
            if len(getattr(module, "active_adapters", ())) != 1:
                return ()
            key = module.active_adapters[0]
            if key not in module.lora_A or key not in module.lora_B:
                return ()
            a, b = module.lora_A[key], module.lora_B[key]
            if any(
                type(m) is not torch.nn.Linear
                or m.bias is not None
                or not m.weight.requires_grad
                or m.weight.dtype != torch.bfloat16
                or m.weight._backward_hooks
                or m.weight._post_accumulate_grad_hooks
                or m._forward_hooks
                or m._forward_pre_hooks
                or m._backward_hooks
                or m._backward_pre_hooks
                for m in (a, b)
            ) or (a.out_features, b.in_features) != (16, 16):
                return ()
            need += 3 * tokens * (a.in_features + b.out_features + 32) * 2
            selected.append(module)
    if need > spare or len(set(selected)) != 60:
        return ()
    if selected[0].base_layer.weight.is_cuda:
        # Compile each distinct shape before entering the CUDA graph capture.
        layouts = set()
        for module in selected:
            key = module.active_adapters[0]
            layouts.add((module.lora_A[key].in_features, False))
            layouts.add((module.lora_B[key].out_features, True))
        for width, transpose in sorted(layouts):
            _three_grad.warmup(
                *([torch.bfloat16] * 7),
                tokens,
                width,
                transpose,
                16,
                grid=(triton.cdiv(width, 16),),
                num_warps=1,
                enable_fp_fusion=False,
            )
    return tuple(selected)


@contextmanager
def collect_loop_gradients(modules, counts):
    queues = []
    with ExitStack() as restore:
        for module in modules:
            queue = LoopGradients()
            queues.append(queue)
            module._inkling_loop_grads = queue
            restore.callback(delattr, module, "_inkling_loop_grads")
        yield
        if any(queue.calls != 3 or queue.pending for queue in queues):
            raise ProjectionCacheError("incomplete gradients for a repeated adapter")
        if queues:
            counts["three_visit_weight_gradients"] = 2 * len(queues)
