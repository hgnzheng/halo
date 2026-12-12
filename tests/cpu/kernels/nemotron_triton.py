"""BF16 rounding for the CPU Triton interpreter."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton.language as tl
from triton.runtime import interpreter


@contextmanager
def bf16_casts():
    """Model Hopper's nearest-even casts. Triton 3.6's interpreter truncates FP32 to BF16 on store."""
    original = interpreter._convert_float

    def convert(values, source, target, rounding):
        if source == tl.float32 and target == tl.bfloat16:
            return torch.from_numpy(values.copy()).bfloat16().view(torch.uint16).numpy()
        return original(values, source, target, rounding)

    with patch.object(interpreter, "_convert_float", convert):
        yield
