"""Rectangular Qwen3.5 depthwise convolution and FLA operand packing."""

import logging

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.gdn_chunk import GdnQkv, gdn_qkv_kernel
from halo.runtime.device_caps import BF16_TARGETS, capability

logger = logging.getLogger(__name__)


@triton.jit
def _window(X, W, token, channel, length):
    time = token % length
    acc = tl.full((2048,), 0, tl.float32)
    for j in tl.static_range(4):
        off = (token + j - 3) * 8192 + channel
        x = tl.load(X + off, mask=time >= 3 - j, other=0).to(tl.float32)
        w = tl.load(W + channel * 4 + j).to(tl.float32)
        acc = tl.fma(x, w, acc)
    return acc


@triton.jit
def conv_qkv_kernel(X, W, B, Q, K, V, QR, KR, Beta, length):
    # Adjacent causal windows reuse the same four coefficients. Reset at each sequence.
    token = tl.program_id(0)
    tile = tl.program_id(1)
    channel = tile * 2048 + tl.arange(0, 2048)
    if W is None:
        # Packing after the native convolution.
        y = tl.load(X + token * 8192 + channel)
    else:
        acc = _window(X, W, token, channel, length)
        # causal-conv1d uses the CUDA fast exponential and multiplies by the
        # reciprocal. A correctly rounded division can cross a BF16 midpoint.
        gate = 1.0 / (1.0 + tl.exp2(acc * -1.4426950408889634))
        y = (acc * gate).to(tl.bfloat16)
    if tile < 2:
        heads = tl.reshape(y.to(tl.float32), (16, 128))
        inv = 1.0 / tl.sqrt(tl.sum(heads * heads, 1) + 1.0e-6)
        dst = token * 2048 + tl.arange(0, 2048)
        rows = token * 16 + tl.arange(0, 16)
        result = tl.reshape(heads * inv[:, None], (2048,))
        if tile == 0:
            tl.store(Q + dst, result)
            tl.store(QR + rows, inv)
            idx = token * 32 + tl.arange(0, 32)
            tl.store(Beta + idx, tl.sigmoid(tl.load(B + idx).to(tl.float32)))
        else:
            tl.store(K + dst, result)
            tl.store(KR + rows, inv)
    else:
        tl.store(V + token * 4096 + channel - 4096, y)


def supports_conv_qkv(x, b, module, kwargs, *, packed=False):
    w = module.conv1d.weight
    return (
        (env_flag("HALO_OPT_HF_PACK_BETA") if packed else env_flag("HALO_OPT_HF_CONV_QKV"))
        and x.is_cuda
        and x.dtype == b.dtype == torch.bfloat16
        and x.is_contiguous()
        and b.is_contiguous()
        and w.is_contiguous()
        and (packed or (w.dtype == torch.bfloat16 and x.shape[1] % 64 == 0))
        and tuple(w.shape) == (8192, 1, 4)
        and module.conv1d.bias is None
        and x.shape[-1] == 8192
        and 0 < x.numel() < 2**31
        and b.shape == (*x.shape[:2], 32)
        and (module.key_dim, module.value_dim, module.head_k_dim, module.head_v_dim) == (2048, 4096, 128, 128)
        and module.activation in ("silu", "swish")
        and all(value is None or (name == "use_cache" and value is False) for name, value in kwargs.items())
        and capability(x.device) in BF16_TARGETS
    )


class ConvQkv(torch.autograd.Function):
    """Fuse the four-tap causal window with normalization and the sigmoid gate."""

    @staticmethod
    def forward(ctx, x, w, b):
        batch, length = x.shape[:2]
        q = x.new_empty(batch, length, 16, 128)
        k = torch.empty_like(q)
        v = x.new_empty(batch, length, 32, 128)
        qr = x.new_empty(batch, length, 16, dtype=torch.float32)
        kr = torch.empty_like(qr)
        beta = torch.empty_like(b)
        conv_qkv_kernel[(batch * length, 4)](x, w, b, q, k, v, qr, kr, beta, length, num_warps=4)
        ctx.save_for_backward(x, w, q, k, qr, kr, beta)
        return q, k, v, beta

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv, dbeta):
        x, w, q, k, qr, kr, beta = ctx.saved_tensors
        dy = torch.empty_like(x)
        gdn_qkv_kernel[(x.size(0) * x.size(1), 4)](
            dy, q, k, None, qr, kr, dq.contiguous(), dk.contiguous(), dv.contiguous(), True, num_warps=4
        )
        db = torch.ops.aten.sigmoid_backward.default(dbeta, beta)
        if w is None:
            return dy, None, db

        # Use the same SiLU derivative, channel-last weight reduction and
        # determinism setting as the installed causal-conv1d autograd function.
        from causal_conv1d.cpp_functions import causal_conv1d_bwd_function  # noqa: PLC0415

        dx, dw, _, _ = causal_conv1d_bwd_function(
            x.transpose(1, 2), w, None, dy.transpose(1, 2), None, None, None, None, False, True
        )
        return dx.transpose(1, 2), dw, db


@torch.enable_grad()
def matches_native_conv(device):
    """Warm the specialization before training. Check native SM90 arithmetic separately from CPU parity."""
    from causal_conv1d import causal_conv1d_fn  # noqa: PLC0415

    generator = torch.Generator(device=device)
    checks = []
    labels = []
    for seed in (114, 724, 0, 1, 2):
        generator.manual_seed(seed)
        options = {"generator": generator, "dtype": torch.bfloat16, "device": device}
        # Include sequence resets and the weight-gradient reduction across a batch.
        batch = 1 if seed else 2
        shapes = (batch, 64, 8192), (8192, 4), (batch, 64, 32)
        x, w, b = (torch.randn(shape, **options).requires_grad_() for shape in shapes)
        raw = causal_conv1d_fn(x.transpose(1, 2), w, activation="silu").transpose(1, 2).contiguous()
        native = (*GdnQkv.apply(raw), b.sigmoid())
        fused = ConvQkv.apply(x, w, b)
        grads = tuple(torch.randn(t.shape, **options) for t in native)
        want = torch.autograd.grad(native, (x, w, b), grads)
        got = torch.autograd.grad(fused, (x, w, b), grads)
        for name, reference, output in zip(
            ("q", "k", "v", "beta", "dx", "dw", "db"), (*native, *want), (*fused, *got), strict=True
        ):
            checks.append(torch.count_nonzero(reference != output))
            labels.append((seed, name))
    mismatches = [(seed, name, n) for (seed, name), n in zip(labels, torch.stack(checks).tolist(), strict=True) if n]
    if mismatches:
        logger.warning("Native convolution differences (seed, tensor, elements) %s", mismatches)
    return not mismatches


@triton.jit
def chunk_norm_kernel(Q, K, V, H, G, Z, W, Raw, Inv, Out, eps, scale, SPLIT_ROWS: tl.constexpr):
    """Finish the chunk delta rule and gate its rounded output without rereading it."""
    chunk = tl.program_id(0)
    head = tl.program_id(1)
    time = tl.arange(0, 64)
    feature = tl.arange(0, 128)
    rows = chunk * 64 + time
    hv = rows * 32 + head
    qk = rows * 16 + head // 2
    state = (chunk * 32 + head) * 16384
    pos = hv[:, None] * 128 + feature[None, :]
    off = qk[:, None] * 128 + feature[None, :]
    q = tl.load(Q + off)
    k = tl.load(K + off)
    h = tl.load(H + state + feature[:, None] * 128 + feature[None, :])
    if SPLIT_ROWS:
        # Split token rows on SM120. Both products keep the full contraction width.
        first = (chunk * 64 + tl.arange(0, 32)) * 16 + head // 2
        left = Q + first[:, None] * 128 + feature[None, :]
        lo = tl.dot(tl.load(left), h)
        hi = tl.dot(tl.load(left + 32 * 16 * 128), h)
        history = tl.reshape(tl.permute(tl.join(lo, hi), (2, 0, 1)), (64, 128))
    else:
        history = tl.dot(q, h)
    scores = tl.dot(q, tl.trans(k))
    g = tl.load(G + hv)
    causal = time[:, None] >= time[None, :]
    decay = tl.exp2(tl.where(causal, g[:, None] - g[None, :], 0.0))
    local = tl.dot(tl.where(causal, scores * decay, 0.0).to(tl.bfloat16), tl.load(V + pos))
    raw = ((history * tl.exp2(g)[:, None]) * scale + local * scale).to(tl.bfloat16)
    tl.store(Raw + pos, raw)
    x = raw.to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, 1) / 128.0 + eps)
    tl.store(Inv + hv, inv)
    z = tl.load(Z + pos).to(tl.float32)
    w = tl.load(W + feature).to(tl.float32)
    tl.store(Out + pos, (x * inv[:, None]) * w[None, :] * z * tl.sigmoid(z))


def chunk_norm(q, k, v, h, g, z, weight, eps, scale):
    raw = torch.empty_like(v)
    inv = torch.empty_like(g)
    out = torch.empty_like(v)
    split_rows = q.is_cuda and capability(q.device) == (12, 0)
    chunk_norm_kernel[(q.shape[0] * q.shape[1] // 64, 32)](
        q, k, v, h, g, z, weight, raw, inv, out, eps, scale, split_rows, num_warps=8, num_stages=1, enable_fp_fusion=False
    )
    return out, raw, inv


def chunk_norm_backward(dy, raw, z, weight, inv, eps):
    from fla.modules.norm.fused_norm_gate import layer_norm_gated_bwd  # noqa: PLC0415

    dx, dz, dw, _, _ = layer_norm_gated_bwd(
        dy=dy.contiguous().view(-1, 128),
        x=raw.view(-1, 128),
        g=z.view(-1, 128),
        weight=weight,
        bias=None,
        activation="silu",
        eps=eps,
        mean=None,
        rstd=inv.view(-1),
        dresidual=None,
        has_residual=False,
        is_rms_norm=True,
        x_dtype=raw.dtype,
    )
    return dx.view_as(raw), dz.view_as(z), dw
