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


def _can_reuse_output(y, grad, gates, idx):
    # scatter_grad loads each pack before storing it. The read and write pitches must match.
    if (
        y.requires_grad
        or y._base is not None
        or y.stride() != (y.size(1), 1)
        or y.untyped_storage().nbytes() != y.nbytes
        or grad.size(1) != y.size(1)
        or gates.dtype != torch.bfloat16
        or (y.is_cuda and torch.cuda.is_current_stream_capturing())
    ):
        return False
    start = y.data_ptr()
    end = start + y.nbytes
    for tensor in (grad, gates, idx):
        storage = tensor.untyped_storage()
        base = storage.data_ptr()
        if base < end and start < base + storage.nbytes():
            return False
    return True


def scatter(grad, y, gates, idx, *, packed_k=0, bias=None, groups=None, reuse_output=False):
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
    reuse = (
        reuse_output and packed_k == 8 and bias is None and groups is None and _can_reuse_output(y, grad, gates, idx)
    )
    de = y if reuse else y.new_empty(y.shape)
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
        ),
    )
    return de, dw if packed_k else dw.to(gates.dtype)


def glu(gate, up, y, grad=None, dg=None, du=None, *, biases=(None, None, None), clamp=None):
    module = warmed("experts", gate)
    if module is None:
        return False
    bg, bu, groups = biases
    width = gate.size(1) if up is not None else gate.size(1) // 2
    if (
        width % 4
        or not _rows(gate, up, bg, bu, y, dg, du)
        or (up is None and not gate.is_contiguous())
        or (grad is not None and grad.dtype != torch.bfloat16)
        or (y is not None and not y.is_contiguous())
        or (bg is not None and (bu is None or groups is None or not bg.is_contiguous() or not bu.is_contiguous()))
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
