"""Per-forward reuse in Mini attention and the two message-bearing passes."""

from unittest.mock import patch

import pytest
import torch

from halo.models.attention import inkling2_relative_flex as attention
from halo.models.families import inkling2_gate as gates
from halo.models.families import inkling2_messages as messages
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.families.inkling2_banks import decoder_casts, gate_consumer, layer_inverses, rms_destination
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model


@pytest.mark.parametrize("first_window", [None, 3])
def test_one_document_scan_per_layout(monkeypatch, first_window):
    monkeypatch.setattr(attention.inkling_mini.options, "mask_cache", True)
    pos = torch.tensor([[0, 1, 2, 3, 4, 0, 1]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0]])

    def bounds(window):
        return attention._cached_prefill_bounds(pos, mask, window, 1, pos.size(1))

    with patch.object(attention, "_first_keys", wraps=attention._first_keys) as scan:
        bounds(first_window)
        full, valid = bounds(None)
        sliding, padding = bounds(3)
        assert torch.equal(full, torch.tensor([[0, 0, 0, 0, 0, 5, 5]]))
        assert torch.equal(sliding, torch.tensor([[0, 0, 0, 1, 2, 5, 5]]))
        assert valid is padding and torch.equal(valid, mask)
        assert bounds(pos.size(1))[0] is full
        assert scan.call_count == 1
    pos[0, 4] = 0
    mask[0, 1] = 0
    updated, padding = bounds(3)
    assert updated[0, 4].item() == 4
    assert padding is not valid and torch.equal(padding, mask)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_autocast_bank_shares_storage_but_preserves_each_reader_gradient(dtype):
    torch.manual_seed(19)
    norm = torch.nn.RMSNorm(64, eps=1e-6, elementwise_affine=False)
    blocks = torch.randn(2, 1, 9, 2, 64, dtype=dtype, requires_grad=True)
    partial = torch.randn(2, 1, 9, 64, dtype=dtype, requires_grad=True)
    queries = torch.randn(12, 4, 64, requires_grad=True)
    inputs = blocks, partial, queries

    def read(cached):
        outputs = []
        with torch.autocast("cpu", dtype=torch.bfloat16):
            for block, part in zip(blocks.unbind(), partial.unbind(), strict=True):
                for index, query in enumerate(queries.unbind()):
                    if cached:
                        states = messages.message_stack(norm, block, part, index)
                        outputs.append(messages.scalar_read(states, query))
                    else:
                        bank = norm(torch.cat((block, part.unsqueeze(-2)), -2).float())
                        weights = ((bank @ query.T) * 64**-0.5).softmax(-2)
                        outputs.append(weights.transpose(-1, -2) @ bank)
        return torch.stack(outputs)

    reference = read(False)
    with messages.message_cache(), patch.object(messages, "_read_stages", wraps=messages._read_stages) as stages:
        actual = read(True)
        banks = set()
        for call in stages.call_args_list:
            keys, _, values = call.args
            assert keys.dtype == values.dtype == torch.bfloat16 and keys.data_ptr() == values.data_ptr()
            banks.add(keys.data_ptr())
        assert len(banks) == 2
    grad = torch.randn_like(reference)
    assert torch.equal(actual, reference)
    for got, expected in zip(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(reference, inputs, grad), strict=True
    ):
        assert torch.equal(got, expected)


def test_sliding_gate_cast_matches_three_separate_norm_outputs_and_gradients():
    torch.manual_seed(21)
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    model.config._attn_implementation = "eager"
    excite_messages(model)
    layer = model.model.layers[model.config.loop_layer_index_start].bfloat16().requires_grad_(False)
    norm = layer.input_layernorm
    assert norm not in decoder_casts(layer, torch.bfloat16)
    width = model.config.hidden_size
    x = torch.randn(1, 9, width, dtype=torch.bfloat16, requires_grad=True)
    block = torch.randn_like(x).unsqueeze(-2)
    bank = torch.randn(1, 9, 4, width, requires_grad=True)
    positions = torch.arange(x.size(1))
    kwargs = {"position_ids": positions[None], "relative_distance": positions[:, None] - positions[None, :]}
    normalized = []
    project = norm.forward

    def cast_output(hidden):
        assert hidden.dtype == torch.float32
        result = project(hidden).to(rms_destination(norm, hidden))
        normalized.append(result)
        return result

    def check_inputs(module, args, inputs):
        for view, name in zip(normalized, ("hidden_states", "key_hidden_states", "value_hidden_states"), strict=True):
            assert view.dtype == torch.bfloat16 and inputs[name] is view

    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = layer(x, block, bank, **kwargs)
        with (
            patch.object(norm, "forward", cast_output),
            layer.self_attn.register_forward_pre_hook(check_inputs, with_kwargs=True),
        ):
            actual = layer(x, block, bank, _inkling_layer_inverses=(1e-6, {}), **kwargs)
    assert len(normalized) == 3 and torch.equal(actual, expected)
    grad = torch.randn_like(expected)
    for got, reference in zip(
        torch.autograd.grad(actual, (x, bank), grad), torch.autograd.grad(expected, (x, bank), grad), strict=True
    ):
        assert torch.equal(got, reference)


def test_deferred_gate_is_bound_to_the_right_norm_and_respects_hooks():
    apply_inkling2_patches()
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).bfloat16().requires_grad_(False)
    h = torch.randn(1, 2, model.config.hidden_size)
    found = set()
    for layer in model.model.layers[model.config.loop_layer_index_start : model.config.loop_layer_index_end]:
        found.add(layer.attention_type)
        casts = decoder_casts(layer, torch.bfloat16, has_messages=True)
        for name in ("q", "k", "v", "mlp"):
            gate = getattr(layer, name + "_message_gate")
            norm = (
                layer.post_attention_layernorm
                if name == "mlp"
                else getattr(layer, name + "_input_layernorm", getattr(layer, "input_layernorm", None))
            )
            gates.install_w6_rmsnorm(norm)
            norm._inkling_wave5_fused = True
            assert gate_consumer(gate) is None
            with layer_inverses(None, casts, layer):
                assert gate_consumer(gate) is norm
                assert gates._can_defer_mix(gate, norm, h)
                for module in (gate, norm):
                    with module.register_forward_hook(lambda *args: None):
                        assert not gates._can_defer_mix(gate, norm, h)
                with torch.nn.modules.module.register_module_forward_pre_hook(lambda *args: None):
                    assert not gates._can_defer_mix(gate, norm, h)
            assert gate_consumer(gate) is None
    assert found == {"sliding_attention", "full_attention"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
