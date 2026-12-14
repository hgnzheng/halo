"""Packed release loader from the verified single-device harness."""

import torch

from inkling_core import need


def family(cuda):
    from halo.models.attention.inkling2_relative_flex import (
        register_inkling2_relative_flex,
    )
    from halo.models.families.inkling2 import apply_inkling2_patches

    apply_inkling2_patches()
    return dict(text_config=register_inkling2_relative_flex(), vision_config="eager") if cuda else "eager"


def load_release(path, cuda=False):
    from halo.model_loading.finalization import finalize_loaded_model
    from transformers import AutoModelForImageTextToText

    m, info = AutoModelForImageTextToText.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation=family(cuda),
        output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        need(
            not info.get(key),
            f"checkpoint incompatibility {key} {str(info.get(key))[:200]}",
        )
    if cuda:
        m = m.to("cuda")
    finalize_loaded_model(m)
    need(
        getattr(m.config, "quantization_config", None) is None,
        "packed config survived dequantization",
    )
    layers = m.model.language_model.layers
    for layer in layers:
        for p in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            need(p.dtype == torch.bfloat16 and not p.is_meta, "unmaterialized expert")
    return m
