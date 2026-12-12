"""Round intermediate FP32 values to BF16 at the same points on host and Hopper."""

import triton
import triton.language as tl

INTERPRET = tl.constexpr(triton.knobs.runtime.interpret)


@triton.jit
def bf16(x):
    if INTERPRET:
        # Triton 3.6's interpreter truncates FP32 casts, including implicit casts on store.
        u = x.to(tl.float32).to(tl.uint32, bitcast=True)
        hi = (u + 32767 + ((u >> 16) & 1)) >> 16
        hi = tl.where((u & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, hi)
        return hi.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    else:
        return x.to(tl.bfloat16)


@triton.jit
def fp32(x):
    if INTERPRET and x.dtype == tl.bfloat16:
        # The BF16 and FP32 exponents have the same bias, even for subnormals.
        bits = x.to(tl.uint16, bitcast=True).to(tl.uint32) << 16
        return bits.to(tl.float32, bitcast=True)
    else:
        return x.to(tl.float32)
