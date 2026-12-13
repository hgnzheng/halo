"""Vectorized BF16 kernels for expert-parallel training. A miss leaves the Triton path intact."""

import torch

from halo.kernels.cuda_nvrtc.runtime import warmed


def _rows(*args):
    # An eight-channel transfer can split into two aligned groups of four on sliced views.
    return all(
        t.dtype == torch.bfloat16
        and t.stride(-1) == 1
        and t.shape[-1] % 4 == 0
        and t.stride(0) % 4 == 0
        and t.data_ptr() % 8 == 0
        and t.numel()
        for t in args
        if t is not None
    )


def permute(x, ids, weights, experts, counts, *, packed=False, fp=False):
    module = warmed("experts", x)
    if (
        module is None
        or not _rows(x)
        or counts is None
        or not 0 < ids.numel() < 2**31 - 256
        or not 1 <= experts <= 256
        or not 1 <= ids.size(1) <= 8
        or ids.size(0) != len(x)
        or ids.shape != weights.shape
        or weights.dtype != torch.float32
        or ids.dtype not in (torch.int32, torch.long)
    ):
        return None
    live = sum(counts)
    blocks = min((ids.numel() + 255) // 256, module.capacity("route", 256))
    if not blocks or not 0 < live <= ids.numel():
        return None
    hist = ids.new_empty((blocks, 256), dtype=torch.int32)
    ends = hist.new_empty(experts + 1)
    inv = ids.new_empty(ids.shape, dtype=torch.long)
    idx, groups = inv.new_empty(live), inv.new_empty(live)
    dest = hist.new_empty(0 if packed else ids.numel())
    gates = weights.new_empty(live, dtype=torch.float32 if fp else torch.bfloat16)
    ordered = x.new_empty((live, x.size(1)))
    module.launch(
        "route",
        blocks,
        256,
        (
            ids.long().contiguous(),
            weights.contiguous(),
            x,
            ordered,
            hist,
            ends,
            inv,
            dest,
            idx,
            groups,
            gates,
            len(x),
            ids.size(1),
            experts,
            x.size(1),
            x.stride(0),
            live,
            int(packed),
            int(fp),
        ),
        cooperative=True,
    )
    torch._assert_async(ends[-1], "DeepEP receive counts disagree with the received expert ids")
    return ordered, idx, gates, groups, ends[:-1], inv, dest


def _valid_weights(gates):
    return gates is None or (gates.dtype in (torch.float32, torch.bfloat16) and gates.is_contiguous())


def combine(y, inverse, gates=None, bias=None, groups=None):
    module = warmed("experts", y)
    if (
        module is None
        or not _rows(y, bias)
        or not _valid_weights(gates)
        or not inverse.numel()
        or inverse.dtype not in (torch.int32, torch.long)
        or (bias is not None and (groups is None or not bias.is_contiguous()))
    ):
        return None
    out = y.new_empty((len(inverse), y.size(1)))
    args = (
        y,
        inverse.long().contiguous(),
        gates,
        bias,
        None if bias is None else groups.long().contiguous(),
        out,
        len(y),
        len(inverse),
        inverse.size(1),
        y.size(1),
        y.stride(0),
        int(gates is not None and gates.dtype == torch.float32),
    )
    module.launch("combine", len(out), 256, args)
    return out


def scatter(grad, y, gates, idx, *, packed_k=0, bias=None, groups=None, mask=None):
    module = warmed("experts", grad)
    if (
        module is None
        or y is None
        or not 0 <= len(grad) * packed_k <= 2**32
        or not _rows(grad, y, bias)
        or not _valid_weights(gates)
        or (bias is not None and (groups is None or not bias.is_contiguous()))
    ):
        return None
    if mask is not None and (
        groups is None
        or bias is None
        or mask.shape != (len(bias), len(y))
        or len(bias) > 256
        or mask.dtype != torch.bfloat16
        or not mask.is_contiguous()
        or mask.device != y.device
    ):
        return None
    de = y.new_empty(y.shape)
    dw = (
        grad.new_zeros((len(grad), packed_k), dtype=torch.float32)
        if packed_k
        else gates.new_empty(len(y), dtype=torch.float32)
    )
    module.launch(
        "scatter_grad",
        len(y),
        128,
        (
            grad,
            y,
            gates,
            idx.long().contiguous(),
            bias,
            None if bias is None else groups.long().contiguous(),
            de,
            dw,
            y.size(1),
            y.stride(0),
            grad.stride(0),
            packed_k,
            int(gates.dtype == torch.float32),
            mask,
            0 if mask is None else len(mask),
            len(y),
        ),
    )
    return de, dw if packed_k else dw.to(gates.dtype)


def glu(gate, up, y, grad=None, dg=None, du=None, *, biases=(None, None, None), clamp=None):
    module = warmed("experts", gate)
    if module is None:
        return False
    bg, bu, groups = biases
    packed = up is None
    width = gate.size(1) // 2 if packed else gate.size(1)
    if (
        width % 4
        or not _rows(gate, up, bg, bu, y, dg, du)
        or (packed and (not gate.is_contiguous() or (dg is not None and not dg.is_contiguous())))
        or (grad is not None and grad.dtype != torch.bfloat16)
        or (y is not None and not y.is_contiguous())
        or (
            bg is not None
            and (
                groups is None
                or not bg.is_contiguous()
                or (bu is None and (not packed or bg.size(1) != 2 * width))
                or (bu is not None and (not bu.is_contiguous() or bg.shape != bu.shape or bg.size(1) != width))
            )
        )
    ):
        return False
    if grad is not None:
        grad = grad.contiguous()
        if grad.data_ptr() % 8:
            return False
    alpha, limit = clamp or (0.0, 0.0)
    args = (
        gate,
        up,
        bg,
        bu,
        None if groups is None else groups.long().contiguous(),
        y,
        grad,
        dg,
        du,
        len(gate),
        width,
        gate.stride(0),
        up.stride(0) if up is not None else 0,
        dg.stride(0) if dg is not None else 0,
        du.stride(0) if du is not None else 0,
        int(clamp is not None),
        float(alpha),
        float(limit),
    )
    module.launch("glu", len(gate), 256, args)
    return True


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, module):
        rows, width = x.numel() // x.shape[-1], x.shape[-1]
        y = torch.empty_like(x)
        inv = x.new_empty(rows, dtype=torch.float32)
        full = int(weight.dtype == torch.float32)
        module.launch("rmsnorm_fwd", rows, 256, (x, weight, y, inv, width, float(eps), full))
        ctx.module = module
        ctx.full = full
        ctx.save_for_backward(x, weight, inv)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, weight, inv = ctx.saved_tensors
        rows, width = inv.numel(), x.shape[-1]
        dy = grad.contiguous()
        if dy.data_ptr() % 8:
            dy = dy.clone()
        groups = min(rows, 512)
        dx, dw = torch.empty_like(x), torch.empty_like(weight)
        partial = inv.new_empty((groups, width))
        ctx.module.launch(
            "rmsnorm_bwd", groups, 256, (dy, x, weight, inv, dx, partial, rows, width, ctx.full)
        )
        ctx.module.launch("rmsnorm_dw", (width + 255) // 256, 256, (partial, dw, groups, width, ctx.full))
        return dx, dw, None, None


def rmsnorm(x, weight, eps):
    """Fused BF16 RMSNorm on SM90/100/103/120 for width <= 3072. Returns None on fallback."""
    module = warmed("experts", x)
    if (
        module is None
        or x.dtype != torch.bfloat16
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or weight.device != x.device
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 8
        or weight.data_ptr() % (16 if weight.dtype == torch.float32 else 8)
        or x.is_neg()
        or weight.is_neg()
        or weight.shape != (x.shape[-1],)
        or not 0 < x.shape[-1] <= 3072
        or x.shape[-1] % 4
        or not 0 < x.numel() // x.shape[-1] < 2**31 - 512
    ):
        return None
    return _RMSNorm.apply(x, weight, float(eps), module)
