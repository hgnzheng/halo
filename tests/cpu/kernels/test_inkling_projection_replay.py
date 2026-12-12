"""BF16 projections and dynamic label rows across repeated Mini visits."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.kernels.inkling_chunked_head import HeadTileReplay
from halo.kernels.inkling_dense import prepare_qkv
from halo.kernels.inkling_loop_lora import LoopLoRA, collect_loop_gradients, loop_candidates
from halo.kernels.inkling_projection_cache import ProjectionCacheError
from halo.models.families.inkling2_trunk import base_projection, low_projection, shared_qkv


def _linear(in_features, out_features):
    return nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)


def _projection(width, counts):
    module = nn.Module()
    module.active_adapters = ["active"]
    module.disable_adapters = module.merged = module.lora_variant = False
    module.base_layer = _linear(64, width).requires_grad_(False)
    module.lora_A = nn.ModuleDict({"active": _linear(64, 16)})
    module.lora_B = nn.ModuleDict({"active": _linear(16, width)})
    module._inkling_w6_dispatches = counts
    module._inkling_wave5_fused = True
    return module


def _sliding_attention():
    counts = {}
    attention = nn.Module()
    projections = []
    for name, width in zip(("q_proj", "k_proj", "v_proj"), (64, 32, 32), strict=True):
        child = nn.Module()
        child.linear = _projection(width, counts)
        setattr(attention, name, child)
        projections.append(child.linear)
    layer = SimpleNamespace(attention_type="sliding_attention", self_attn=attention)
    assert prepare_qkv([layer]) == 1
    return attention, projections, counts


@pytest.mark.parametrize("shared", [True, False])
def test_qkv_live_adapters_and_separate_cast_gradients(shared):
    torch.manual_seed(731)
    attention, modules, counts = _sliding_attention()
    for _ in range(3):
        source = torch.randn(2, 8, 64)
        # Distinct cast edges keep separate adjoints even with identical forward values.
        xs = [(source if shared else torch.randn_like(source)).bfloat16().requires_grad_() for _ in modules]
        projected, eager = [], []
        with shared_qkv(attention, shared):
            for x, module in zip(xs, modules, strict=True):
                a, b = module.lora_A["active"], module.lora_B["active"]
                base = base_projection(module, module.base_layer, x)
                projected.append(base + 2.0 * b(low_projection(module, a, x)))
                eager.append(module.base_layer(x) + 2.0 * b(a(x)))
        torch.testing.assert_close(projected, eager, rtol=0, atol=0)
        trainable = [p for p in attention.parameters() if p.requires_grad]
        assert len(trainable) == 6
        grads = [torch.randn_like(y) for y in eager]
        got = torch.autograd.grad(projected, xs + trainable, grads)
        reference = torch.autograd.grad(eager, xs + trainable, grads)
        torch.testing.assert_close(got, reference, rtol=0, atol=0)
        with torch.no_grad():
            for param in trainable:
                param.add_(torch.randn_like(param))
    assert counts == ({"packed_qkv": 3, "batched_qkv_lora": 3} if shared else {})


def test_qkv_does_not_bypass_hooks_or_reuse_mutated_adapter():
    attention, modules, counts = _sliding_attention()
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    a0, a1, a2 = (m.lora_A["active"] for m in modules)
    handle = a1.register_forward_hook(lambda module, args, y: torch.ones_like(y))
    with shared_qkv(attention, True):
        low_projection(modules[0], a0, x)
        assert (low_projection(modules[1], a1, x) == 1).all()
    assert not counts
    handle.remove()
    with shared_qkv(attention, True):
        low_projection(modules[0], a0, x)
        with torch.no_grad():
            a2.weight.zero_()
        assert low_projection(modules[2], a2, x).count_nonzero() == 0
    assert counts == {"batched_qkv_lora": 1}


def test_qkv_requires_all_three_fused_adapters():
    attention, modules, counts = _sliding_attention()
    attention._inkling_wave5_fused = True
    modules[2]._inkling_wave5_fused = False
    x = torch.randn(4, 64, dtype=torch.bfloat16)
    with shared_qkv(attention, True):
        base_projection(modules[0], modules[0].base_layer, x)
        low_projection(modules[0], modules[0].lora_A["active"], x)
    assert not counts


@torch.no_grad()
def test_head_replay_scatter_preserves_prior_tiles_and_masks_tail():
    replay = HeadTileReplay()
    replay.x = torch.empty(3, 5)
    replay.y = torch.empty(3, dtype=torch.long)
    replay.divisor = torch.empty(())
    replay.dx = torch.empty_like(replay.x)
    replay.metrics = torch.empty(3)

    def update():
        active = replay.y != -100
        replay.dx.copy_(replay.x * replay.y[:, None] / replay.divisor)
        replay.metrics.copy_(torch.stack((active.sum(), replay.y[active].sum(), replay.x[active].sum())))

    replay.graph = SimpleNamespace(replay=update)
    x = torch.arange(40, dtype=torch.float32).reshape(8, 5).requires_grad_()
    index = torch.tensor([0, 2, 3, 6])
    labels = torch.tensor([9, 2, 3, 7])
    totals, dx = torch.zeros(3), torch.zeros_like(x)
    for rows, y in zip(index.split(3), labels.split(3), strict=True):
        replay._scatter(x, y, torch.tensor(4.0), rows, dx, totals)
    expected = torch.zeros_like(x)
    expected[index] = x[index] * labels[:, None] / 4
    assert torch.equal(dx, expected)
    assert torch.equal(totals, torch.stack((torch.tensor(4), labels.sum(), x[index].sum())))


@pytest.mark.parametrize("width", [32, 64, 128])
def test_ordered_loop_backward_and_repeated_updates(width):
    torch.manual_seed(865)
    projection = _projection(width, {})
    x = torch.randn(3, 2, 32, 64, dtype=torch.bfloat16, requires_grad=True)
    a, b = projection.lora_A["active"], projection.lora_B["active"]
    params = x, a.weight, b.weight
    counts = {}
    for _ in range(2):
        for p in params:
            p.grad = None
        dy = torch.randn(3, 2, 32, width, dtype=torch.bfloat16)
        ref = [projection.base_layer(t) + b(a(t)) * 2.0 for t in x.unbind()]
        for idx in (2, 1, 0):
            ref[idx].backward(dy[idx], retain_graph=True)
        grads = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        with collect_loop_gradients([projection], counts):
            queue = projection._inkling_loop_grads
            candidate = [
                LoopLoRA.apply(projection.base_layer(t), t, a(t).detach(), a.weight, b.weight, 2.0, queue)
                for t in x.unbind()
            ]
            for idx in (2, 1, 0):
                assert torch.equal(candidate[idx], ref[idx])
                candidate[idx].backward(dy[idx], retain_graph=True)
        assert not hasattr(projection, "_inkling_loop_grads") and not queue.pending
        assert counts["three_visit_weight_gradients"] == 2
        for expected, actual in zip(grads, params, strict=True):
            assert torch.equal(actual.grad, expected)
        with torch.no_grad():
            a.weight.add_(torch.randn_like(a.weight))
            b.weight.add_(torch.randn_like(b.weight))


def test_repeated_adapters_require_spare_bytes_and_three_calls():
    layers = []
    for _ in range(24):
        names = ("q_proj", "k_proj", "v_proj", "o_proj", "relative_position_bias")
        attention = SimpleNamespace(**{name: SimpleNamespace(linear=_projection(32, {})) for name in names})
        layers.append(SimpleNamespace(self_attn=attention))
    assert not loop_candidates(layers, 1024, 1)
    assert not loop_candidates(layers, 4097, 8 << 30)
    assert len(loop_candidates(layers, 4096, 8 << 30)) == 60
    assert len(loop_candidates(layers, 2464, 8 << 30)) == 60
    chosen = loop_candidates(layers, 1024, 8 << 30)
    assert len(chosen) == 60
    with pytest.raises(ProjectionCacheError, match="incomplete"), collect_loop_gradients(chosen, {}):
        pass
    assert all(not hasattr(p, "_inkling_loop_grads") for p in chosen)
    with chosen[2].lora_A["active"].weight.register_hook(lambda x: x):
        assert not loop_candidates(layers, 1024, 8 << 30)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
