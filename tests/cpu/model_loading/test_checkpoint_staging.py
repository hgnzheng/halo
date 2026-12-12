"""Multi-shard reads, slot reuse, conversion order and rotary buffers on CPU."""

from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as qwen

from halo.entrypoints import model_setup
from halo.model_loading.lazy_safetensors import materialization as weights
from halo.model_loading.lazy_safetensors import meta_shell, staging
from halo.model_loading.lazy_safetensors.conversion import Concat


def test_prefetch_default_and_opt_out(monkeypatch):
    monkeypatch.delenv("HALO_SAFETENSORS_PREFETCH", raising=False)
    assert weights.SafetensorsWeightLoader("", {}, "cuda:0")._stage
    assert not weights.SafetensorsWeightLoader("", {})._stage
    monkeypatch.setenv("HALO_SAFETENSORS_PREFETCH", "0")
    assert not weights.SafetensorsWeightLoader("", {}, "cuda:0")._stage


def test_reuse_across_dtypes_and_chunk_boundaries(monkeypatch):
    monkeypatch.setattr(staging, "_SLOT_BYTES", 64)
    inputs = [torch.arange(115).reshape(5, 23).T, torch.zeros(0), torch.tensor(7), torch.arange(73).bfloat16()]
    actual = list(staging.staged_tensors(inputs * 3, torch.device("cpu")))
    for expected, result in zip(inputs * 3, actual, strict=True):
        assert torch.equal(expected, result) and expected.dtype == result.dtype


def test_copy_stream_fences_and_close(monkeypatch):
    """Emulate DMA that reads its source only at event completion, including a cancelled load."""
    monkeypatch.setattr(staging, "_SLOT_BYTES", 64)
    original_empty, original_copy = torch.empty, torch.Tensor.copy_
    busy, slots, waits = {}, set(), []
    submitted = []

    class Event:
        def __init__(self, dst, src):
            self.lock = Lock()
            self.dst, self.src = dst, src
            self.address = src.data_ptr()
            assert self.address in slots and self.address not in busy
            busy[self.address] = self

        def synchronize(self):
            # Stream drain and a worker waiting for reuse may await the same event.
            with self.lock:
                if busy.get(self.address) is self:
                    original_copy(self.dst, self.src)
                    del busy[self.address]

    def empty(*args, **kwargs):
        pin = kwargs.pop("pin_memory", False)
        kwargs["device"] = "cpu"
        tensor = original_empty(*args, **kwargs)
        if pin:
            slots.add(tensor.data_ptr())
        return tensor

    def copy(dst, src, non_blocking=False):
        if non_blocking:
            submitted.append(Event(dst, src))
            return dst
        assert dst.data_ptr() not in busy
        return original_copy(dst, src)

    def drain():
        for event in list(busy.values()):
            event.synchronize()

    caller = SimpleNamespace(wait_event=waits.append)
    stream = SimpleNamespace(
        wait_stream=lambda other: waits.append(other),
        record_event=lambda: submitted[-1],
        synchronize=drain,
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: caller)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.Tensor, "copy_", copy)
    inputs = [torch.arange(39 + i).float() for i in range(9)]
    result = list(staging.staged_tensors(inputs, torch.device("cuda")))
    assert not busy and 0 < len(slots) <= 4 and len(submitted) > len(inputs)
    assert len(waits) == 2 * len(inputs)
    assert all(torch.equal(x, y) for x, y in zip(inputs, result, strict=True))
    stream_load = staging.staged_tensors(inputs, torch.device("cuda"))
    first = next(stream_load)
    stream_load.close()
    assert not busy and torch.equal(first, inputs[0])


@pytest.mark.parametrize("stage", [False, True])
def test_cross_shard_ranged_fan_in(tmp_path, monkeypatch, stage):
    monkeypatch.setattr(staging, "_SLOT_BYTES", 1024)
    paths = {"left": "a.safetensors", "right": "b.safetensors", "idx": "a.safetensors"}
    left = torch.arange(96).reshape(3, 8, 4).bfloat16()
    right = -left
    idx = torch.tensor([2**48 + 1])
    save_file({"left": left, "idx": idx}, tmp_path / paths["left"])
    save_file({"right": right}, tmp_path / paths["right"])
    opened = []
    original = weights.safe_open

    def observe(path, **kwargs):
        opened.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(weights, "safe_open", observe)
    loader = weights.SafetensorsWeightLoader(str(tmp_path), paths)
    loader._stage = stage
    model = nn.Module()
    model.bank = nn.Parameter(torch.empty(3, 8, 8, device="meta"), requires_grad=False)
    model.register_buffer("idx", torch.empty_like(idx, device="meta"))
    plans = [
        weights.WeightPlan(
            weights.WeightAction.EXPERT_SHARD, paths["left"], "left", "bank", 1, 2, 5, (Concat(2, ("right",)),), 8
        ),
        weights.WeightPlan(weights.WeightAction.REPLICATE, paths["idx"], "idx", "idx"),
        weights.WeightPlan(weights.WeightAction.IGNORE, "missing", "ignored", "ignored"),
    ]
    loader.load_into_model(model, plans, torch.bfloat16, frozenset({"bank"}))
    assert torch.equal(model.bank, torch.cat([left, right], 2)[:, 2:5].float())
    assert not model.bank.requires_grad and model.bank.dtype == torch.float32
    assert torch.equal(model.idx, idx) and model.idx.dtype == idx.dtype
    assert len(opened) == len(set(opened)) == 2 and not loader._handles
    plans[0].shard_total = 9
    with pytest.raises(RuntimeError, match="declares 9"):
        loader.load_into_model(model, plans)
    assert not loader._handles


def test_parallel_master_casts(tmp_path):
    model = nn.Module()
    values = {f"w{i}": torch.randn(512, 1024, dtype=torch.bfloat16) for i in range(6)}
    path = "weights.safetensors"
    save_file(values, tmp_path / path)
    plans = []
    for key, value in values.items():
        model.register_parameter(key, nn.Parameter(torch.empty_like(value, device="meta")))
        plans.append(weights.WeightPlan(weights.WeightAction.REPLICATE, path, key, key))
    loader = weights.SafetensorsWeightLoader(str(tmp_path), dict.fromkeys(values, path))
    loader.load_into_model(model, plans, torch.float32)
    for key, value in model.named_parameters():
        assert value.dtype == torch.float32 and torch.equal(value, values[key].float())


@pytest.mark.parametrize(
    "config_type,text,vision",
    [
        (qwen.Qwen3_5MoeConfig, qwen.Qwen3_5MoeTextRotaryEmbedding, qwen.Qwen3_5MoeVisionRotaryEmbedding),
        (muse.MuseGlimmerConfig, muse.MuseGlimmerTextRotaryEmbedding, muse.MuseGlimmerVisionRotaryEmbedding),
    ],
)
def test_four_buffers_no_second_model(monkeypatch, config_type, text, vision):
    config = config_type()

    def leaves():
        return nn.ModuleList([text(config.text_config), vision(config.vision_config)])

    expected = dict(leaves().named_buffers())
    assert len(expected) == 4
    with torch.device("meta"):
        model = leaves()
    monkeypatch.setattr(meta_shell, "_instantiate_from_config_on_meta", lambda *a, **k: pytest.fail("full twin"))
    meta_shell._materialize_nonpersistent_buffers_from_config_twin(model, None, config, torch.bfloat16, False)
    for name, tensor in model.named_buffers():
        assert tensor.dtype == expected[name].dtype and torch.equal(tensor, expected[name])
    assert not model.state_dict()


@pytest.mark.parametrize("save,image,skip", [("no", False, True), ("steps", False, False), ("no", True, False)])
def test_media_processor_scope(monkeypatch, save, image, skip):
    processor, tokenizer = object(), object()
    monkeypatch.setattr(model_setup, "probe_checkpoint", lambda *a, **kw: (None, True))
    monkeypatch.setattr(model_setup, "load_model_and_tokenizer", lambda *a, **kw: (None, tokenizer))
    monkeypatch.setattr(model_setup, "_load_vlm_model_and_processor", lambda *a, **kw: (None, processor, tokenizer))
    policy = model_setup.load_policy_model(
        SimpleNamespace(resume_checkpoint=None),
        SimpleNamespace(save_strategy=save, push_to_hub=False, eval_strategy="no", eval_on_start=False),
        SimpleNamespace(model_name_or_path="composite", model_revision=None, trust_remote_code=False),
        SimpleNamespace(text_only_model=False),
        vlm_run=image,
        pretokenized_text=True,
    )
    assert policy.is_vlm and policy.tokenizer is tokenizer
    assert policy.processing_class is (tokenizer if skip else processor)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
