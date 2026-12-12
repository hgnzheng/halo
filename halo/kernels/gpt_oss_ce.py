"""Completion loss, token accuracy and entropy sharing a bounded vocabulary projection."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _statistics(Z, Stats, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(Z + row * V + cols, cols < V, other=-float("inf")).to(tl.float32)
    peak, arg = tl.max(logits, axis=0, return_indices=True)
    p = tl.exp(logits - peak)
    index = (row * tl.cdiv(V, BLOCK) + part) * 4
    tl.store(Stats + index, peak)
    tl.store(Stats + index + 1, tl.sum(p, axis=0))
    tl.store(Stats + index + 2, tl.sum(tl.where(cols < V, logits - peak, 0.0) * p, axis=0))
    tl.store(Stats + index + 3, part * BLOCK + arg)


@triton.jit
def _combine(Z, Stats, Y, LSE, Loss, Hits, Entropy, V: tl.constexpr, PARTS: tl.constexpr, PAD: tl.constexpr):
    row = tl.program_id(0)
    parts = tl.arange(0, PAD)
    start = Stats + (row * PARTS + parts) * 4
    maxima = tl.load(start, parts < PARTS, other=-float("inf"))
    peak, best = tl.max(maxima, axis=0, return_indices=True)
    pred = tl.load(Stats + (row * PARTS + best) * 4 + 3).to(tl.int32)
    offsets = tl.where(parts < PARTS, maxima - peak, 0.0)
    scale = tl.exp(offsets)
    masses = tl.load(start + 1, parts < PARTS, other=0.0)
    partial = tl.load(start + 2, parts < PARTS, other=0.0)
    mass = tl.sum(scale * masses, axis=0)
    moment = tl.sum(tl.where(parts < PARTS, scale * (partial + offsets * masses), 0.0), axis=0)
    log_mass = tl.log(mass)
    y = tl.load(Y + row)
    gold = tl.load(Z + row * V + y, (y >= 0) & (y < V), other=float("nan")).to(tl.float32)
    tl.store(LSE + 2 * row, peak)
    tl.store(LSE + 2 * row + 1, log_mass)
    tl.store(Loss + row, log_mass - (gold - peak))
    tl.store(Hits + row, pred == y)
    tl.store(Entropy + row, log_mass - moment / mass)


@triton.jit
def _differentiate(Z, Y, LSE, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ptr = Z + row * V + cols
    logits = tl.load(ptr, cols < V, other=0.0).to(tl.float32)
    dz = tl.exp((logits - tl.load(LSE + 2 * row)) - tl.load(LSE + 2 * row + 1)) - (cols == tl.load(Y + row)).to(
        tl.float32
    )
    tl.store(ptr, dz, cols < V)


def loss_and_grad_(logits, targets, loss, hits, entropy):
    """Overwrite a compact chunk's logits with the derivative of the summed loss."""
    rows, vocab = logits.shape
    block = 4096
    parts = triton.cdiv(vocab, block)
    stats = loss.new_empty((rows, parts, 4))
    lse = loss.new_empty((rows, 2))
    _statistics[(rows, parts)](logits, stats, vocab, block)
    _combine[(rows,)](
        logits, stats, targets, lse, loss, hits, entropy, vocab, parts, triton.next_power_of_2(parts), num_warps=1
    )
    _differentiate[(rows, parts)](logits, targets, lse, vocab, block)


class CompletionCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, targets, chunk):
        rows, vocab = x.size(0), weight.size(0)
        logits = x.new_empty((min(chunk, rows), vocab))
        losses = x.new_empty(rows, dtype=torch.float32)
        hits = x.new_empty(rows, dtype=torch.int32)
        entropy = torch.empty_like(losses)
        dx = torch.empty_like(x) if ctx.needs_input_grad[0] else None
        dw = torch.empty_like(weight) if ctx.needs_input_grad[1] else None
        for start in range(0, rows, chunk):
            span = slice(start, min(rows, start + chunk))
            z = logits[: x[span].size(0)]
            torch.mm(x[span], weight.T, out=z)
            loss_and_grad_(z, targets[span], losses[span], hits[span], entropy[span])
            if dx is not None:
                torch.mm(z, weight, out=dx[span])
            if dw is not None:
                torch.addmm(dw, z.T, x[span], beta=int(start > 0), out=dw)
        if rows == 0 and dw is not None:
            dw.zero_()
        ctx.save_for_backward(dx, dw)
        count, total_entropy = hits.sum(), entropy.sum()
        ctx.mark_non_differentiable(count, total_entropy)
        return losses.sum(), count, total_entropy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _hits, _entropy):
        dx, dw = ctx.saved_tensors
        keep = torch._C._autograd._get_current_graph_task_keep_graph()
        ctx.maybe_clear_saved_tensors()

        def scale(tensor):
            if tensor is None:
                return None
            return tensor.mul(grad) if keep else tensor.mul_(grad)

        return scale(dx), scale(dw), None, None
