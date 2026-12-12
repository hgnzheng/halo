"""Training epilogues for Lightning's 4096 + 6144 + 64 packed input projection."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.cuda_nvrtc.mamba import projection, projection_grad
from halo.kernels.cuda_nvrtc.runtime import warmed
from halo.kernels.nemotron_conv import PackedConv
from halo.kernels.nemotron_discretization import discretize, sum_adjoints
from halo.kernels.nemotron_gated_rms import GatedRMSNorm
from halo.kernels.nemotron_graph import active_block
from halo.kernels.nemotron_ssd import GroupedSSD, document_tensor, tiled_chunk_scan
from halo.kernels.tensor_memo import TensorMemo


@triton.jit
def _time_step(dt, bias):
    # Keep the two rounding points of the model's BF16 bias add and softplus.
    bias = bias.to(tl.bfloat16)
    raw = (dt.to(tl.float32) + bias[None, :].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    # Avoid cancellation in log(1+exp(x)) for very negative time steps.
    a = tl.exp(-tl.abs(raw))
    log1p = tl.where(a < 0.01, a * (1.0 - 0.5 * a + a * a / 3.0), tl.log(1.0 + a))
    smooth = (tl.maximum(raw, 0.0) + log1p).to(tl.bfloat16).to(tl.float32)
    return smooth


@triton.jit
def _project_conv(
    X,
    Win,
    P,
    W,
    Bias,
    DTBias,
    Id,
    XBC,
    Delta,
    length,
    LOWER: tl.constexpr,
    UPPER: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
):
    # Recompute three boundary rows per tile to keep all four taps on chip.
    tile, part = tl.program_id(0), tl.program_id(1)
    offset = tl.program_id(2) * length
    lane = tl.arange(0, M)
    t = tile * (M - 3) + lane - 3
    row = offset + t
    cols = part * 64 + tl.arange(0, 64)
    keep = (t >= 0) & (t < length)
    store = (lane >= 3) & keep
    acc = tl.full((M, 64), 0.0, tl.float32)
    for block in range(0, 2688 // K):
        k = block * K + tl.arange(0, K)
        x = tl.load(X + row[:, None] * 2688 + k[None, :], keep[:, None], 0)
        w = tl.load(Win + cols[:, None] * 2688 + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc)
    projected = acc.to(tl.bfloat16)
    tl.store(P + row[:, None] * 10304 + cols[None, :], projected, store[:, None])
    if part == 160:
        bias = tl.load(DTBias + tl.arange(0, 64))
        smooth = _time_step(projected, bias)
        tl.store(Delta + row[:, None] * 64 + tl.arange(0, 64)[None, :], tl.clamp(smooth, LOWER, UPPER), store[:, None])
    elif part >= 64:
        c = cols - 4096
        y = tl.load(Bias + c).to(tl.float32)[None, :] + tl.full((M, 64), 0.0, tl.float32)
        valid = store
        for j in tl.static_range(4):
            if Id is not None:
                # Run IDs are unique across disjoint documents, even on repeated labels.
                here = tl.load(Id + row, store, -1)
                prev = tl.load(Id + row - j, store & (t >= j), -2)
                valid = valid & (prev == here)
            idx = tl.maximum(lane - j, 0)[:, None] + tl.full((M, 64), 0, tl.int32)
            value = tl.gather(projected, idx, axis=0)
            tap = tl.load(W + c * 4 + 3 - j).to(tl.float32)
            y += tl.where(valid[:, None], value.to(tl.float32), 0.0) * tap[None, :]
        tl.store(XBC + row[:, None] * 6144 + c[None, :], y * tl.sigmoid(y), store[:, None])


@triton.jit
def _split_conv(
    P,
    W,
    Bias,
    DTBias,
    Id,
    XBC,
    Delta,
    length,
    LOWER: tl.constexpr,
    UPPER: tl.constexpr,
    BLOCK: tl.constexpr,
    T: tl.constexpr,
):
    batch, tile, part = tl.program_id(2), tl.program_id(1), tl.program_id(0)
    t = tile * T + tl.arange(0, T)
    row = (batch * length + t).to(tl.int64)
    keep = t < length
    if part == 6144 // BLOCK:
        h = tl.arange(0, 64)
        dt = tl.load(P + row[:, None] * 10304 + 10240 + h[None, :], keep[:, None], 0)
        smooth = _time_step(dt, tl.load(DTBias + h))
        tl.store(Delta + row[:, None] * 64 + h[None, :], tl.clamp(smooth, LOWER, UPPER), keep[:, None])
    else:
        c = part * BLOCK + tl.arange(0, BLOCK)
        acc = tl.load(Bias + c).to(tl.float32)[None, :] + tl.full((T, BLOCK), 0.0, tl.float32)
        valid = keep
        for j in tl.static_range(4):
            if Id is not None:
                prev = tl.load(Id + row - j, keep & (t >= j), -1)
                here = tl.load(Id + row, keep, -1)
                valid = valid & (here == prev)
            z = tl.load(P + (row[:, None] - j) * 10304 + 4096 + c[None, :], (valid & (t >= j))[:, None], 0).to(
                tl.float32
            )
            w = tl.load(W + c * 4 + 3 - j).to(tl.float32)
            acc += z * w[None, :]
        tl.store(XBC + row[:, None] * 6144 + c[None, :], acc * tl.sigmoid(acc), keep[:, None])


class ProjectionConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, weight, bias, dt_bias, ids, limits, linear=None):
        batch, length, _ = source.shape
        xbc = source.new_empty((batch, length, 6144))
        delta = source.new_empty((batch, length, 64), dtype=torch.float32)
        ctx.cuda_module = None
        if linear is None:
            projected = source
            ctx.cuda_module = projection(projected, weight, bias, dt_bias, ids, xbc, delta, limits)
            if ctx.cuda_module is not None:
                ctx.save_for_backward(projected, weight, bias, dt_bias, ids)
                ctx.limits = limits
                return projected[..., :4096], xbc, delta
            _split_conv[(49, triton.cdiv(length, 8), batch)](
                projected, weight, bias, dt_bias, ids, xbc, delta, length, *limits, 128, 8
            )
        else:
            projected = source.new_empty((batch, length, 10304))
            _project_conv[(triton.cdiv(length, 61), 161, batch)](
                source,
                linear,
                projected,
                weight,
                bias,
                dt_bias,
                ids,
                xbc,
                delta,
                length,
                *limits,
                64,
                64,
                num_warps=4,
                num_stages=3,
            )
        ctx.save_for_backward(projected, weight, bias, dt_bias, ids, linear, source if linear is not None else None)
        ctx.limits = limits
        return projected[..., :4096], xbc, delta

    @staticmethod
    @once_differentiable
    def backward(ctx, dgate, dxbc, ddelta):
        if ctx.cuda_module is not None:
            return projection_grad(ctx.cuda_module, *ctx.saved_tensors, dxbc, dgate, ddelta, ctx.limits)
        from causal_conv1d.cpp_functions import (  # noqa: PLC0415
            causal_conv1d_bwd_function,
        )

        p, w, b, dt_bias, ids, linear, source = ctx.saved_tensors
        dp = torch.empty_like(p)
        dp[..., :4096].copy_(dgate)
        # Write the channel-last adjoint directly into the projection gradient.
        _, dw, db, _ = causal_conv1d_bwd_function(
            p[..., 4096:10240].transpose(1, 2),
            w,
            b,
            dxbc.transpose(1, 2),
            ids,
            None,
            None,
            dp[..., 4096:10240].transpose(1, 2),
            False,
            True,
        )
        # Keep the softplus adjoint in the projection dtype without a nested autograd engine.
        dt = p[..., 10240:]
        raw = dt + dt_bias.to(dt.dtype)
        smooth = torch.nn.functional.softplus(raw)
        inside = (smooth >= ctx.limits[0]) & (smooth <= ctx.limits[1])
        ddt = torch.ops.aten.softplus_backward.default(torch.where(inside, ddelta.to(dt.dtype), 0), raw, 1.0, 20.0)
        dbias = ddt.sum((0, 1)).to(dt_bias.dtype)
        dp[..., 10240:].copy_(ddt)
        if linear is not None:
            dlinear = dp.flatten(0, 1).T @ source.flatten(0, 1)
            return dp @ linear, dw, db, dbias, None, None, dlinear
        return dp, dw, db, dbias, None, None


@triton.jit
def _gated_norm(X, Gate, W, Y, DY, DX, DG, DW, stride, eps, N: tl.constexpr, B: tl.constexpr):
    row, group = tl.program_id(0), tl.program_id(1)
    i = group * B + tl.arange(0, B)
    ix = row.to(tl.int64) * N + i
    x = tl.load(X + ix).to(tl.float32)
    z = tl.load(Gate + row.to(tl.int64) * stride + i).to(tl.float32)
    w = tl.load(W + i).to(tl.float32)
    sig = tl.sigmoid(z)
    silu = z * sig
    v = x * silu
    inv = tl.rsqrt(tl.sum(v * v, 0) / B + eps)
    y = v * inv
    if DY is None:
        tl.store(Y + ix, w * y)
    else:
        grad = tl.load(DY + ix).to(tl.float32)
        gn = grad * w
        dv = (gn - y * (tl.sum(gn * y, 0) / B)) * inv
        tl.store(DX + ix, dv * silu)
        tl.store(DG + ix, dv * x * sig * (1.0 + z * (1.0 - sig)))
        tl.store(DW + ix, grad * y)


class GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, group, cached):
        x = x.contiguous()
        ctx.save_for_backward(x, gate, weight)
        ctx.eps, ctx.group = eps, group
        if cached is not None:
            return cached
        out = torch.empty_like(x, dtype=gate.dtype)
        n = weight.numel()
        _gated_norm[(x.numel() // n, n // group)](
            x, gate, weight, out, None, None, None, None, gate.stride(-2), eps, n, group
        )
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, gate, w = ctx.saved_tensors
        n = w.numel()
        dx = torch.empty_like(x)
        dg = torch.empty_like(x, dtype=gate.dtype)
        dw = torch.empty_like(x, dtype=torch.float32)
        _gated_norm[(x.numel() // n, n // ctx.group)](
            x, gate, w, None, grad.contiguous(), dx, dg, dw, gate.stride(-2), ctx.eps, n, ctx.group
        )
        return dx, dg, dw.view(-1, n).sum(0).to(w.dtype), None, None, None


@torch.enable_grad()
def warm_mamba(device, *, packed, gated):
    """Load the selected pointwise kernels before the first expert dispatch without advancing RNG state."""
    x = torch.zeros((1, 16, 4096), device=device, dtype=torch.float32, requires_grad=True)
    p = x.new_zeros((1, 16, 10304), dtype=torch.bfloat16, requires_grad=True)
    if gated:
        for dtype in (torch.bfloat16, torch.float32):
            weight = x.new_ones(4096, dtype=dtype, requires_grad=True)
            y = GatedRMSNorm.apply(x, p[..., :4096], weight, 1e-5, 512, None)
            torch.autograd.grad(y.sum(), (x, p, weight))
    if packed:
        w = p.new_zeros((6144, 4), requires_grad=True)
        b = p.new_zeros(6144, requires_grad=True)
        a = x.new_zeros(64)
        for dtype in (torch.bfloat16, torch.float32):
            dt = x.new_zeros(64, dtype=dtype, requires_grad=True)
            partials = x.new_zeros((1, 64, 2))
            sum_adjoints(partials, partials, dt)
            for index_type in (None, torch.int32, torch.int64):
                ids = p.new_zeros((1, 16), dtype=index_type) if index_type is not None else None
                gate, v, k, q, delta = PackedConv.apply(p, w, b, dt, ids, (0.0, float("inf")))
                discretize(v.unflatten(-1, (64, 64)), delta, a)
                torch.autograd.grad((gate.sum(), v.sum(), k.sum(), q.sum(), delta.sum()), (p, w, b, dt))


def gated_norm(x, gate, weight, eps, group, cached):
    # Forward and checkpoint replay must bind the same adjoint.
    ready = (
        warmed("mamba", x) is not None and group == 512 and x.dtype == torch.float32 and gate.dtype == torch.bfloat16
    )
    op = GatedRMSNorm if ready or env_flag("HALO_NEMOTRON_GATED_RMS") else GatedNorm
    return op.apply(x, gate, weight, eps, group, cached)


def _contiguous_ids(ids):
    # The native convolution adjoint compares IDs across taps. Give each
    # contiguous run a distinct value even if a packed row reuses a label.
    starts = torch.nn.functional.pad(ids[:, 1:] != ids[:, :-1], (1, 0), value=False)
    return starts.cumsum(1, dtype=torch.int32)


def _mamba(x, win, wc, bc, bias, log_a, d, norm, wout, *tail):
    ids, doc, limits, eps = tail if len(tail) == 4 else (None, *tail)
    if env_flag("HALO_NEMOTRON_PACKED_CONV"):
        p = torch.nn.functional.linear(x, win)
        gate, v, k, q, dt = PackedConv.apply(p, wc.squeeze(1), bc, bias, ids, limits)
    elif (
        env_flag("HALO_NEMOTRON_PROJECT_CONV")
        and win.dtype == x.dtype == torch.bfloat16
        and win.shape == (10304, 2688)
        and win.is_contiguous()
        and x.is_contiguous()
    ):
        gate, conv, dt = ProjectionConv.apply(x, wc.squeeze(1), bc, bias, ids, limits, win)
        v, k, q = conv.split((4096, 1024, 1024), dim=-1)
    else:
        p = torch.nn.functional.linear(x, win)
        gate, conv, dt = ProjectionConv.apply(p, wc.squeeze(1), bc, bias, ids, limits)
        v, k, q = conv.split((4096, 1024, 1024), dim=-1)
    with torch.autocast("cuda", enabled=False):
        # Keep the boundary state in the graph pool. It belongs to this layer until backward.
        y = GroupedSSD.apply(
            v.unflatten(-1, (64, 64)),
            dt,
            -log_a.float().exp(),
            k.contiguous().unflatten(-1, (8, 128)),
            q.contiguous().unflatten(-1, (8, 128)),
            d,
            None,
            doc,
            False,
            limits,
            {},
        )
        z = gated_norm(y.flatten(-2), gate, norm, eps, 512, None)
    return torch.nn.functional.linear(z, wout)


def mixer_forward(mixer, hidden, ids, slot):
    batch, length, _ = hidden.shape
    packed = env_flag("HALO_NEMOTRON_PACKED_CONV")
    if ids is not None and not packed:
        if not hasattr(mixer_forward, "documents"):
            mixer_forward.documents = TensorMemo(_contiguous_ids)
        ids = mixer_forward.documents(ids)
    graph = active_block.get()
    if (
        graph is not None
        and mixer.norm.group_size == 512
        and type(mixer.in_proj) is type(mixer.out_proj) is torch.nn.Linear
        and mixer.in_proj.bias is mixer.out_proj.bias is None
        and not any(m._forward_hooks or m._forward_pre_hooks for m in (mixer.in_proj, mixer.norm, mixer.out_proj))
    ):
        args = (
            hidden,
            mixer.in_proj.weight,
            mixer.conv1d.weight,
            mixer.conv1d.bias,
            mixer.dt_bias,
            mixer.A_log,
            mixer.D,
            mixer.norm.weight,
            mixer.out_proj.weight,
        )
        doc = document_tensor(ids, hidden)
        args += (doc,) if ids is None else (ids, doc)
        result = graph.run(_mamba, args, (tuple(mixer.time_step_limit), mixer.norm.variance_epsilon))
        if result is not None:
            return result
    projected = mixer.in_proj(hidden).contiguous()
    operands = (
        projected,
        mixer.conv1d.weight.squeeze(1).contiguous(),
        mixer.conv1d.bias,
        mixer.dt_bias,
        ids,
        mixer.time_step_limit,
    )
    if packed:
        gate, x, b, c, delta = PackedConv.apply(*operands)
    else:
        gate, xbc, delta = ProjectionConv.apply(*operands)
        x, b, c = xbc.split([4096, 1024, 1024], -1)
    with torch.autocast(hidden.device.type, enabled=False):
        y = tiled_chunk_scan(
            x.view(batch, length, 64, 64),
            delta,
            -mixer.A_log.float().exp(),
            b.view(batch, length, 8, 128),
            c.view(batch, length, 8, 128),
            mixer.D,
            None,
            False,
            mixer.time_step_limit,
            ids,
            slot=slot,
        )
    return mixer.out_proj(mixer.norm(y.reshape(batch, length, 4096), gate).to(hidden.dtype))
