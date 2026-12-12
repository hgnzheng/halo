"""Map BF16 routing coefficients between DeepEP slots and ragged expert groups."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["n", "rows"])
def route_weight_kernel(X, Index, Experts, Y, n, rows, BACKWARD: tl.constexpr, PADDED: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    valid = i < n
    src = tl.load(Index + i, mask=valid, other=0)
    if BACKWARD:
        # An off-rank slot points just beyond the end of the sorted gradient.
        live = valid & (src < rows)
    elif PADDED:
        live = valid & (tl.load(Experts + i, mask=valid, other=-1) >= 0)
    else:
        live = valid
    value = tl.load(X + src, mask=live, other=0.0).to(tl.bfloat16)
    if BACKWARD:
        # Match the gradient through the explicit BF16 cast in the forward pass.
        tl.store(Y + i, value.to(tl.float32), mask=valid)
    else:
        tl.store(Y + i, value, mask=valid)


def route_weights(x, index, *, backward=False, padding=None):
    n = index.numel()
    out = torch.empty(n, device=x.device, dtype=torch.float32 if backward else torch.bfloat16)
    if n:
        route_weight_kernel[(triton.cdiv(n, 256),)](
            x.contiguous(), index.contiguous(), padding, out, n, x.numel(), backward, padding is not None
        )
    return out
