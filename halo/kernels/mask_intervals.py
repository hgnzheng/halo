"""Extract contiguous key intervals from strided CUDA attention masks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _intervals_kernel(mask, first, last, n_queries, n_keys, stride_b, stride_q, stride_k, BLOCK: tl.constexpr):
    q = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    row = mask + b * stride_b + q * stride_q
    lane = tl.arange(0, BLOCK)
    lo = n_keys
    hi = -1
    count = 0
    for start in range(tl.cdiv(n_keys, BLOCK)):
        k = start * BLOCK + lane
        allowed = tl.load(row + k.to(tl.int64) * stride_k, mask=k < n_keys, other=False)
        lo = tl.minimum(lo, tl.min(tl.where(allowed, k, n_keys), 0))
        hi = tl.maximum(hi, tl.max(tl.where(allowed, k, -1), 0))
        count += tl.sum(allowed.to(tl.int32), 0)
    index = b * n_queries + q
    # Negative first marks a hole. Empty rows retain the conventional (n_keys, -1).
    contiguous = (count == 0) | (count == hi - lo + 1)
    tl.store(first + index, tl.where(contiguous, lo, -1))
    tl.store(last + index, hi)


def cuda_interval_bounds(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract intervals on device. Negative first indices mark discontiguous rows."""
    batch, _, queries, keys = mask.shape
    first = torch.empty((batch, queries), device=mask.device, dtype=torch.int32)
    last = torch.empty_like(first)
    with torch.cuda.device(mask.device):
        _intervals_kernel[(queries, batch)](
            mask,
            first,
            last,
            queries,
            keys,
            mask.stride(0),
            mask.stride(2),
            mask.stride(3),
            BLOCK=min(1024, triton.next_power_of_2(keys)),
        )
    return first, last


def cuda_key_intervals(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return contiguous intervals, or None for a mask with holes."""
    first, last = cuda_interval_bounds(mask)
    return (first, last) if (first >= 0).all().item() else None
