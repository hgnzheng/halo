"""Within-chunk Mamba-2 decay exp(sum(a[s+1:l+1])) and its adjoint."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decay(a, out, heads, chunks, sb, sh, sc, sl, T: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    batch = group // (heads * chunks)
    head, chunk = group // chunks % heads, group % chunks
    i = tl.arange(0, T)
    v = tl.load(a + batch * sb + head * sh + chunk * sc + i * sl)
    below = i[:, None] > i[None, :]
    sums = tl.cumsum(tl.where(below, v[:, None], 0.0), axis=0)
    decay = tl.where(i[:, None] >= i[None, :], tl.exp(sums), 0.0)
    tl.store(out + group * T * T + i[:, None] * T + i[None, :], decay)


@triton.jit
def _decay_grad(out, grad, da, heads, chunks, sb, sh, sc, si, sj, T: tl.constexpr):
    group = tl.program_id(0).to(tl.int64)
    batch = group // (heads * chunks)
    head, chunk = group // chunks % heads, group % chunks
    i = tl.arange(0, T)
    g = tl.load(grad + batch * sb + head * sh + chunk * sc + i[:, None] * si + i[None, :] * sj)
    d = tl.load(out + group * T * T + i[:, None] * T + i[None, :])
    # a[p] contributes only to intervals s < p <= l. Sum over the stop
    # positions l first, then over all start positions s below p.
    below = i[:, None] > i[None, :]
    suffix = tl.cumsum(tl.where(below, g * d, 0.0), axis=0, reverse=True)
    tl.store(da + group * T + i, tl.sum(tl.where(below, suffix, 0.0), axis=1))


class ChunkDecay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        batch, heads, chunks, length = a.shape
        out = a.new_empty((batch, heads, chunks, length, length))
        _decay[(batch * heads * chunks,)](a, out, heads, chunks, *a.stride(), length)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad):
        (out,) = ctx.saved_tensors
        batch, heads, chunks, length, _ = out.shape
        da = out.new_empty((batch, heads, chunks, length))
        _decay_grad[(batch * heads * chunks,)](out, grad, da, heads, chunks, *grad.stride(), length)
        return da
