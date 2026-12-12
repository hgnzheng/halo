"""Unpadded Gemma SFT masks, metadata and rotary layout decisions."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Gemma4TextConfig
from transformers.masking_utils import create_masks_for_generate

from halo.kernels.gemma4_attention_policy import flash_shape
from halo.models.attention import sdpa_flex_sliding as sliding
from halo.trainers.loop.gemma4_targets import CountGemmaTargets


def test_short_bf16_flash_requires_explicit_opt_in():
    for length in (1024, 1275, 1536, 2047):
        assert not flash_shape(1, length, 256, 1024, short_bf16=True)
        assert flash_shape(1, length, 256, 1024, short_bf16=True, mode=2)
    assert flash_shape(3, 769, 256, 1024, short_bf16=True)
    assert not flash_shape(3, 769, 512, 1024, short_bf16=True)


def _config():
    config = Gemma4TextConfig(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        use_bidirectional_attention="vision",
    )
    config._attn_implementation = sliding.register_flex_sliding_attention()
    return config


@pytest.mark.parametrize("batch,seq", [(1, 3), (2, 4), (1, 5), (4, 17)])
def test_unpadded_text_matches_transformers_without_document_scan(batch, seq):
    config = _config()
    ids = torch.arange(seq).expand(batch, seq)
    mask = torch.ones_like(ids)
    expected = create_masks_for_generate(config, ids[..., None].float(), mask, cache=None, position_ids=ids)
    actual = sliding.gemma4_unpadded_masks(config, ids, mask)
    torch.testing.assert_close(actual, expected)
    band = actual["sliding_attention"]
    if band is not None:
        assert band.untyped_storage().nbytes() == seq**2
        with patch.object(sliding, "_mask_bounds", side_effect=AssertionError("rescanned unpadded mask")):
            cu, longest = sliding.sliding_documents(band, config.sliding_window)
            first, last = sliding._mask_intervals(band)
        assert longest == seq
        assert cu.tolist() == [row * seq for row in range(batch + 1)]
        torch.testing.assert_close((first[..., None] <= ids[0]) & (ids[0] <= last[..., None]), band[:, 0])


@pytest.mark.parametrize("kind", ["unpadded", "padding", "position_ids", "4d", "absent"])
def test_collator_only_marks_unpadded_text(kind):
    row = {"labels": torch.tensor([[2, 1, -100, 3]])}
    if kind != "absent":
        row["attention_mask"] = torch.ones_like(row["labels"])
    if kind == "padding":
        row["attention_mask"][0, -1] = 0
    if kind == "position_ids":
        row["position_ids"] = torch.tensor([[0, 1, 0, 1]])
    if kind == "4d":
        row["attention_mask"] = torch.ones((1, 1, 4, 4), dtype=torch.bool)
    batch = CountGemmaTargets(lambda _: row)([])
    assert batch["_halo_gemma4_target_count"] == 2
    assert batch.get("_halo_gemma4_unpadded", False) is (kind == "unpadded")


def test_invalidated_unpadded_hint_raises_and_other_attention_keeps_original_mask():
    config = _config()
    ids = torch.arange(4)[None]
    mask = torch.tensor([[1, 1, 0, 1]])
    with pytest.raises(RuntimeError, match="masked tokens"):
        sliding.gemma4_unpadded_masks(config, ids, mask)
    config._attn_implementation = "sdpa"
    assert sliding.gemma4_unpadded_masks(config, ids, mask) is mask
    config._attn_implementation = sliding.SDPA_FLEX_SLIDING
    config.use_bidirectional_attention = "all"
    assert sliding.gemma4_unpadded_masks(config, ids, mask) is mask


@pytest.mark.parametrize("seq,expected", [(1024, False), (4096, False), (8192, True), (16384, True)])
def test_long_global_rope_writes_token_major_layout_only_for_varlen(seq, expected, monkeypatch):
    module = SimpleNamespace(config=SimpleNamespace(model_type="gemma4_text", num_attention_heads=16))
    args = (module, 1, seq, 512, torch.bfloat16, torch.device("cuda"))
    # Flash512 consumes token-major QKV even when the full score matrix fits.
    monkeypatch.delenv("HALO_OPT_GEMMA4_FLASH512", raising=False)
    assert sliding._sliding_plan(*args, None, None).global_varlen
    assert not sliding._sliding_plan(*args, None, None, eligible=False).global_varlen
    assert not sliding._sliding_plan(*args, object(), None).global_varlen

    monkeypatch.setenv("HALO_OPT_GEMMA4_FLASH512", "0")
    assert sliding._sliding_plan(*args, None, None).global_varlen is expected
    assert not sliding._sliding_plan(*args, None, None, eligible=False).global_varlen
    assert not sliding._sliding_plan(*args, object(), None).global_varlen


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
