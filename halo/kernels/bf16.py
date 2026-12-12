"""BF16 rounding and dot operands for native Triton and its CPU interpreter."""

import triton
import triton.language as tl

# Triton 3.6 stores BF16 as uint16 in the interpreter. Its implicit downcast
# truncates and its dot passes the raw uint16 values to numpy.matmul.
_INTERPRET = tl.constexpr(triton.knobs.runtime.interpret)


@triton.jit
def round_bf16(x):
    if _INTERPRET:
        bits = x.to(tl.uint32, bitcast=True)
        upper = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        upper = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, upper)
        return upper.to(tl.uint16).to(tl.bfloat16, bitcast=True)
    else:
        return x.to(tl.bfloat16)


@triton.jit
def bf16_dot(a, b, acc):
    if _INTERPRET:
        return tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
    else:
        return tl.dot(a, b, acc)
