"""Single-bank storage, checkpointed messages and shared Mini position data."""

import json
import math
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop import modeling_inkling2_loop as model

from halo.configs import parallelism_arguments as parallel
from halo.kernels import halo_fp8_frozen_moe as experts
from halo.kernels import inkling_memory as memory
from halo.kernels import inkling_mini
from halo.kernels.inkling_retention import (
    Cost,
    capture_plans,
    chunked_loss,
    head_reserve,
    tape_budget,
    uses_chunked_loss,
)
from halo.models.attention.inkling2_relative_flex import _cached_prefill_bounds
from halo.models.families.inkling2 import apply_inkling2_patches, crossing_taps
from halo.models.families.inkling2_banks import cached_block_trunk
from halo.models.families.inkling2_w7 import install_clip, position_scale
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

GIB = 1 << 30


def test_control_and_precedence(monkeypatch):
    monkeypatch.delenv("HALO_INKLING_FP8", raising=False)
    opts = inkling_mini.MiniKernelOptions(True)
    assert opts.fp8_moe_mode == "off" and not opts.budget_dx
    assert not inkling_mini.MiniKernelOptions(False).fp8_moe
    monkeypatch.setenv("HALO_OPT_INKLING_FP8_MOE_MODE", "full")
    monkeypatch.setenv("HALO_OPT_INKLING_W6_ALLCLOSE", "1")
    monkeypatch.setenv("HALO_OPT_INKLING_DENSE_FP8", "1")
    monkeypatch.setenv("HALO_INKLING_FP8", "0")
    assert not inkling_mini.MiniKernelOptions(True).dense_fp8
    assert not inkling_mini.MiniKernelOptions(True).w6_close
    assert not inkling_mini.MiniKernelOptions(True).fp8_moe
    monkeypatch.setenv("HALO_OPT_INKLING_FP8_MOE_MODE", "off")
    monkeypatch.setenv("HALO_OPT_INKLING_W13_TRANSPOSE_CACHE", "1")
    monkeypatch.setenv("HALO_OPT_INKLING_W7_FP8_PROJECTIONS", "down")
    monkeypatch.setenv("HALO_INKLING_FP8", "1")
    opts = inkling_mini.MiniKernelOptions(True)
    assert opts.fp8_moe_mode == "full" and opts.fp8_projections == "both" and not opts.budget_dx
    monkeypatch.setenv("HALO_INKLING_FP8", "8")
    with pytest.raises(ValueError, match="HALO_INKLING_FP8"):
        inkling_mini.MiniKernelOptions(True)


def test_verified_packing_depends_on_available_bytes():
    assert memory.prefer_packed_experts(32768, 112 * GIB, False, False)
    assert memory.prefer_packed_experts(5731, 65 * GIB, False, False)
    assert not memory.prefer_packed_experts(5731, 112 * GIB, False, False)
    assert not memory.prefer_packed_experts(5731, 65 * GIB, True, False)
    assert not memory.prefer_packed_experts(1, None, False, False)


@pytest.mark.parametrize("precision", ["0", "1"])
def test_comparison_uses_same_allocator_ceiling(monkeypatch, precision):
    monkeypatch.setenv("HALO_INKLING_FP8", precision)
    monkeypatch.setattr(inkling_mini, "options", None)
    monkeypatch.setattr(parallel, "launcher_global_world_size", lambda: 1)
    caps = {"sm_major": 9, "sm_minor": 0, "sm_count": 132, "total_bytes": 140 * GIB, "free_bytes": 126 * GIB}
    monkeypatch.setenv("HALO_HARDWARE_CAPS_OVERRIDE", json.dumps(caps))
    monkeypatch.setattr(parallel, "limit_mini_allocations", lambda device, total, available: available)
    args = SimpleNamespace(expert_parallel_size=1, frozen_quantized_experts=False)
    config = SimpleNamespace(use_peft=True, lora_dropout=0)
    training = SimpleNamespace(
        device=torch.device("cuda"),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
    )
    trainer = SimpleNamespace(__name__="DistributedSFTTrainer")
    parallel.configure_mini_training(args, config, training, trainer, SimpleNamespace(model_type="inkling2_loop"))
    assert inkling_mini.options.fp8_moe == (precision == "1")
    assert inkling_mini.options.allocator_limit == 112 * GIB
    assert training.gradient_checkpointing and training.gradient_checkpointing_kwargs["use_reentrant"]


@pytest.mark.parametrize("major,minor,total", [(9, 0, 80), (9, 0, 141), (10, 0, 180), (10, 3, 288), (12, 0, 96)])
@pytest.mark.parametrize("length", [768, 3072, 5120, 12288])
def test_capture_obeys_process_limit(monkeypatch, major, minor, total, length):
    free = (total - 5) * GIB
    caps = {
        "sm_major": major,
        "sm_minor": minor,
        "sm_count": 120,
        "total_bytes": total * GIB,
        "free_bytes": free,
        "p2p_ok": major != 12,
    }
    monkeypatch.setenv("HALO_HARDWARE_CAPS_OVERRIDE", json.dumps(caps))
    monkeypatch.setattr(inkling_mini, "options", None)
    monkeypatch.setattr(parallel, "launcher_global_world_size", lambda: 1)
    cuda = torch.cuda
    calls = []
    monkeypatch.setattr(cuda, "memory_reserved", lambda device: GIB)
    monkeypatch.setattr(cuda.memory, "get_per_process_memory_fraction", lambda device: 1.0)
    monkeypatch.setattr(cuda.memory, "set_per_process_memory_fraction", lambda f, device: calls.append((f, device)))
    training = SimpleNamespace(
        device=torch.device("cuda:0"),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        max_length=length,
        per_device_train_batch_size=1,
    )
    args = SimpleNamespace(
        expert_parallel_size=1,
        frozen_quantized_experts=None,
        use_grouped_gemm=True,
        fp32_experts=False,
        ep_lazy_loading=True,
        merge_expert_lora_on_save=False,
        init_from_scratch=False,
        lowp_precision="bf16",
    )
    config = SimpleNamespace(
        use_peft=True,
        lora_dropout=0,
        lora_target_modules=["q_proj"],
        model_name_or_path="thinkingmachines/Inkling-2-Mini",
    )
    trainer = SimpleNamespace(__name__="DistributedSFTTrainer")
    parallel.configure_mini_training(args, config, training, trainer)
    opts = inkling_mini.options
    assert opts.loop_graph and opts.w8_chunked_head and opts.w13_head_graph
    assert not opts.fp8_moe and opts.packed_gemm == "stock"
    assert opts.w6_attention is (major == 9)
    available = free - math.ceil(total * GIB / 10)
    cap = opts.allocator_limit
    assert cap == available + GIB
    assert calls == [(cap / (total * GIB), training.device)]
    assert memory.capture_capacity(total * GIB, 0, cap, total * GIB) == cap
    assert memory.capture_capacity(3 * GIB, 40 * GIB, cap, total * GIB) == 43 * GIB - math.ceil(total * GIB / 10)
    monkeypatch.setattr(cuda.memory, "get_per_process_memory_fraction", lambda device: 0.4)
    assert memory.limit_mini_allocations("cuda:0", total * GIB, available) == int(total * GIB * 0.4)
    assert len(calls) == 1


@pytest.mark.parametrize("name,value", [("HALO_INKLING_FP8", "1"), ("HALO_OPT_INKLING_PACKED_GEMM", "sm90_v2")])
def test_portable_mini_refuses_hopper_only_options(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match="require Hopper"):
        inkling_mini.MiniKernelOptions(portable_sft=True)


def test_chunked_loss_guard_and_opt_out(monkeypatch):
    assert not uses_chunked_loss()
    with chunked_loss(True):
        assert uses_chunked_loss()
        with chunked_loss(False):
            assert not uses_chunked_loss()
        assert uses_chunked_loss()
    assert not uses_chunked_loss()
    monkeypatch.setenv("HALO_OPT_INKLING_W8_CHUNKED_LM_HEAD", "0")
    opts = inkling_mini.MiniKernelOptions(portable_sft=True)
    assert not opts.w8_chunked_head and not opts.w13_head_graph


@pytest.mark.parametrize("batch,length", [(2, 8192), (1, 16384)])
def test_equal_token_retention_respects_per_shape_peak(monkeypatch, batch, length):
    caps = {"sm_major": 9, "sm_minor": 0, "sm_count": 132, "total_bytes": 141 * GIB, "free_bytes": 77 * GIB}
    monkeypatch.setenv("HALO_HARDWARE_CAPS_OVERRIDE", json.dumps(caps))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 60 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 50 * GIB)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 51 * GIB)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {})
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 1.0)
    tokens = batch * length
    tiled = head_reserve(tokens, 200058, True, False)
    dense = head_reserve(tokens, 200058, False, False)
    assert tiled == 512 * 200058 * 18 and dense == 32 * tiled
    peak = 60 * GIB + tokens * length * 4
    budget = tape_budget(None, peak, tiled)
    assert budget == 137 * GIB - math.ceil(141 * GIB / 10) - peak
    small = tape_budget(None, peak, dense)
    assert budget > small > 0
    sample = {"full": Cost(GIB, 4), "region": Cost(GIB // 2, 2), "gate": Cost(GIB // 4, 1), "down": Cost(GIB // 4, 1)}
    costs = dict.fromkeys(range(48), sample)

    def first_plan(limit):
        return next(capture_plans(costs, costs, limit, GIB // 4, GIB // 4, hybrid=True, cache_enabled=False))[0]

    assert first_plan(budget) == dict.fromkeys(range(48), "full")
    assert set(first_plan(small).values()) != {"full"}


@pytest.mark.parametrize("mode", ["full", "layers_mid", "adaptive"])
def test_one_pack_per_physical_expert_and_cleanup(monkeypatch, mode):
    cap = SimpleNamespace(softcap=5.0)
    act = SimpleNamespace(gate_softcap=cap, up_softcap=cap)
    layers = []
    original = {}
    for i in range(24):
        layer = torch.nn.Module()
        layer.act_fn = act
        for name, width in (("gate_up_proj", 32), ("down_proj", 16)):
            w = torch.randn(3, width, 32, dtype=torch.bfloat16)
            w[:, :, 0].zero_()
            weight = torch.nn.Parameter(w, requires_grad=False)
            setattr(layer, name, weight)
            original[weight] = w.clone()
        layers.append(layer)
    calls = []
    pack = experts.pack_channels

    def counted(rows):
        calls.append(rows.data_ptr())
        return pack(rows)

    monkeypatch.setattr(experts, "pack_channels", counted)
    selected = [i for i in range(24) if inkling_mini.use_fp8_layer(mode, i, 24)]
    with ExitStack() as cleanup:
        scratch = {}
        for i in selected:
            experts.install_frozen_experts(layers[i], cleanup, mode=mode, scratches=scratch)
        assert len(scratch) == 2
        for i in [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]:
            if i not in selected:
                continue
            pair = layers[i]._halo_fp8_experts
            for bank, name in ((pair.gate, "gate_up_proj"), (pair.down, "down_proj")):
                assert bank.weight.data_ptr() == bank.weight_dx.data_ptr()
                assert bank.scale is bank.scale_dx
                assert bank.scratch is scratch["gate_up" if name == "gate_up_proj" else "down"]
                source = original[getattr(layers[i], name)].float()
                peak = source.abs().amax(1)
                scale = torch.where(peak == 0, 1, peak / 448)
                expected = (source * scale.reciprocal()[:, None, :]).to(torch.float8_e4m3fn)
                torch.testing.assert_close(bank.scale, scale, rtol=0, atol=0)
                assert torch.equal(bank.weight.view(torch.uint8), expected.view(torch.uint8))
        assert len(calls) == len(set(calls)) == 2 * len(selected)
    for layer in layers:
        assert not hasattr(layer, "_halo_fp8_experts")
        for weight in layer.parameters():
            assert torch.equal(weight, original[weight])


@pytest.mark.parametrize("sliding_first", [False, True])
def test_one_position_scale_and_mask_bounds_across_passes(sliding_first):
    p = torch.arange(32768)[None]
    valid = torch.ones_like(p)
    if sliding_first:
        _cached_prefill_bounds(p, valid, 128, 1, p.size(1))
    full, keys = _cached_prefill_bounds(p, valid, None, 1, p.size(1))
    first, sliding_keys = _cached_prefill_bounds(p, valid, 128, 1, p.size(1))
    scale = position_scale(p, 8192, 0.1)
    assert keys is sliding_keys and not full.any()
    assert torch.equal(first, (p - 127).clamp_min(0))
    log = model.Inkling2LoopLogScale(SimpleNamespace(log_scaling_n_floor=8192, log_scaling_alpha=0.1))
    assert torch.equal(scale, log(torch.ones(1, 32768, 1, 1), p).flatten(2).squeeze(-1))
    for _ in range(3):
        assert position_scale(p, 8192, 0.1) is scale
        assert _cached_prefill_bounds(p, valid, 128, 1, p.size(1))[0] is first
    cfg = SimpleNamespace(log_scaling_n_floor=8192, log_scaling_alpha=0.1)
    clip = model.Inkling2LoopLogScaledL2Clip(cfg, 1, 4, 2.0)
    states = torch.randn(1, 32768, 1, 4)
    expected = clip(states, p)
    install_clip(clip)
    assert torch.equal(clip(states, p), expected)
    assert not crossing_taps(p, 4)
    p[:, 16384:] -= 16384
    assert crossing_taps(p, 4)[0][1].tolist() == [16384]
    assert position_scale(p, 8192, 0.1)[0, 16384] == 1
    assert _cached_prefill_bounds(p, valid, 128, 1, p.size(1))[0][0, 16384] == 16384
    valid[:, -1] = 0
    assert not _cached_prefill_bounds(p, valid, 128, 1, p.size(1))[1][0, -1]


@pytest.mark.parametrize("tokens", [1024, 2807, 8192, 16384, 20480, 32768])
def test_message_storage_is_charged_by_bytes(tokens):
    config = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3)
    x = torch.empty(1, tokens, 2304, device="meta", dtype=torch.bfloat16)
    size = 2 * 48 * x.nbytes
    assert memory.message_output_bytes(tokens, 2304, 12, 3, 2) == size
    assert not memory.checkpoint_message_outputs(x, config, size * 40)
    assert memory.checkpoint_message_outputs(x, config, size * 40 - 1)
    if tokens == 32768:
        assert size == 13.5 * GIB
        assert memory.checkpoint_message_outputs(x, config, 112 * GIB)


def test_messages_inside_reentrant_checkpoint_match_outside():
    apply_inkling2_patches()
    torch.manual_seed(499)
    lm = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    excite_messages(lm)
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    text = lm.model
    text.requires_grad_(False)
    for layer in text.layers:
        layer.self_attn.q_proj.linear.requires_grad_()
    params = [p for p in text.parameters() if p.requires_grad]
    positions = torch.arange(12)[None]
    x = torch.randn(1, 12, text.config.hidden_size)
    mask_args = {
        "config": text.config,
        "inputs_embeds": x,
        "position_ids": positions,
        "attention_mask": None,
        "cache": None,
    }
    masks = {
        "full_attention": model.create_causal_mask(**mask_args),
        "sliding_attention": model.create_sliding_window_causal_mask(**mask_args),
        "linear_attention": model.create_recurrent_attention_mask(**mask_args),
    }
    grad = torch.randn_like(x)

    def run(compact):
        text.zero_grad(set_to_none=True)
        entry = x.clone().requires_grad_()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            if compact:
                out = cached_block_trunk(
                    text,
                    entry,
                    masks,
                    positions,
                    model.get_relative_distance,
                    cache_inverse=False,
                    checkpoint_messages=True,
                )
            else:
                out = text(
                    inputs_embeds=entry, position_ids=positions, attention_mask=masks, use_cache=False
                ).last_hidden_state
        out.backward(grad)
        return out.detach(), entry.grad, *(p.grad for p in params)

    reference = run(False)
    calls = []
    with text.message_input.register_forward_hook(lambda *_: calls.append(torch.is_grad_enabled())):
        actual = run(True)
    readers = (text.config.loop_num_passes - 1) * (
        text.config.loop_layer_index_end - text.config.loop_layer_index_start
    )
    assert calls == [False] * readers + [True] * readers
    for got, expected in zip(actual, reference, strict=True):
        assert expected is not None and expected.count_nonzero()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
