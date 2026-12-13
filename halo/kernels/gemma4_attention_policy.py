"""Shared sliding-attention admission for Gemma text layers."""

from contextvars import ContextVar
from functools import cache
from typing import NamedTuple

from halo.env import env_flag, env_int

# A0 uses the original dispatch and layout. A1 aligns layout with its
# consumer and starts sliding Flash at 2048 tokens. A2 (default) also admits
# BF16 Flash at 1024 tokens per rank.
ATTENTION_MODE = env_int("HALO_OPT_GEMMA4_ATTENTION_MODE", 2)
if ATTENTION_MODE not in (0, 1, 2):
    raise ValueError("HALO_OPT_GEMMA4_ATTENTION_MODE must be 0, 1 or 2")


@cache
def flash_sliding_enabled() -> bool:
    return env_flag("HALO_OPT_FLASH_SLIDING", True)


class SlidingPlan(NamedTuple):
    module: object
    mask: object
    window: int | None
    geometry: tuple
    use_flash: bool
    documents: tuple | None
    global_varlen: bool = False


# Transformers calls standalone RoPE before invoking its attention registry.
sliding_plan = ContextVar("gemma4_sliding_plan", default=None)


def flash_shape(batch, seq, dim, window, *, short_bf16=False, mode=ATTENTION_MODE):
    minimum = 1024 if short_bf16 and mode == 2 else 2048
    return (
        window is not None
        and window >= 256
        and 128 <= dim <= 256
        and dim % 8 == 0
        and seq >= 512
        and batch * seq >= minimum
    )
