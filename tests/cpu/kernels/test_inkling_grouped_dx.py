"""CPU contracts for Mini's grouped input gradients, BF16 packs and graph bindings."""

from types import SimpleNamespace

import pytest
import torch

from halo.kernels import inkling_fp8_dx, inkling_mini
from halo.kernels import inkling_grouped_dx as dx
from halo.kernels.inkling_dense import prepare_qkv
from halo.kernels.inkling_retention import MIB, Cost, capture_plans
from halo.kernels.inkling_triton_kernels_v5 import _admit_tensor
from halo.models.families.inkling2_bindings import ReplayBindings
from halo.models.families.inkling2_trunk import base_projection, shared_qkv


def test_reusable_transpose_storage():
    # The input of each workspace is the transposed view of the forward codes.
    projections = [torch.empty(128, 2304, width, dtype=torch.float8_e4m3fn, device="meta") for width in (2304, 1152)]
    slots = [inkling_fp8_dx.TransposeScratch(w) for w in projections]
    workspace = sum(slot.codes.nbytes + slot.ones.nbytes for slot in slots)
    assert workspace == 1_020_985_344
    assert dx.cache_size(projections * 24) - workspace == 23_446_167_552


def test_transposes_require_an_explicit_byte_budget(monkeypatch):
    first, second = torch.empty(2, 3, 16, 32, dtype=torch.float8_e4m3fn)
    plans = {object(): [second, first, first]}
    monkeypatch.setattr(inkling_fp8_dx, "transpose_into", lambda w, out: out.copy_(w.mT))
    for budget in (None, 0, first.nbytes - 1):
        assert not inkling_fp8_dx.cache_transposes(plans, budget=budget)
    single = inkling_fp8_dx.cache_transposes(plans, budget=first.nbytes)
    assert list(single) == [first.data_ptr()]
    both = inkling_fp8_dx.cache_transposes(plans, budget=first.nbytes + second.nbytes)
    assert list(both) == [first.data_ptr(), second.data_ptr()]


@pytest.mark.parametrize(
    "free,tokens,expected", [(28, 1024, True), (28, 6144, True), (80, 8192, True), (6, 4096, False)]
)
def test_cache_accounts_for_physical_experts_and_scales(monkeypatch, free, tokens, expected):
    weights = [
        torch.empty((128, width, 2304), device="meta", dtype=torch.bfloat16)
        for _ in range(24)
        for width in (2304, 1152)
    ]
    assert dx.cache_size(weights) == 24_461_180_928 + 5_971_968
    monkeypatch.setenv("HALO_INKLING_FP8", "1")
    opts = inkling_mini.MiniKernelOptions(hopper_sft=True)
    assert not opts.budget_dx and not (
        opts.direct_dx or opts.static_head or opts.quack_head or opts.dense_fp8 or opts.quack_norm
    )
    assert opts.w7_gate_pair and opts.w7_lora_split
    monkeypatch.setattr(dx, "_backend", lambda: None)
    assert not dx.choose_block_cache(opts, weights, free << 30, tokens)
    opts.budget_dx = True  # Exercise the separate two-bank cost model.
    assert dx.choose_block_cache(opts, weights, free << 30, tokens) is expected
    opts.w13_grouped = "native"
    assert not dx.choose_block_cache(opts, weights, free << 30, tokens)


@pytest.mark.parametrize("native", [True, False])
def test_only_native_cache_competes_with_tapes(native):
    rows = {
        v: {
            "full": Cost(64 * MIB, 4),
            "region": Cost(48 * MIB, 3),
            "gate": Cost(32 * MIB, 2),
            "down": Cost(16 * MIB, 1),
        }
        for v in range(4)
    }
    plans = capture_plans(
        rows,
        rows,
        256 * MIB,
        32 * MIB,
        16 * MIB,
        high_capacity=False,
        hybrid=True,
        cache_enabled=native,
        recurrent_bytes=96 * MIB,
    )
    plan, spare = next(plans)
    if native:
        assert spare >= 96 * MIB and set(plan.values()) != {"full"}
        assert next(plans) == (plan, 0)
    else:
        assert spare == 0 and set(plan.values()) == {"full"}


def test_backend_receives_nt_weights_and_m_major_scales(monkeypatch):
    dst = torch.tensor([0, 128, 129], dtype=torch.int32)
    groups = torch.full((256,), -1, dtype=torch.int32)
    groups[dst.long()] = torch.tensor([0, 1, 1], dtype=torch.int32)
    a = dx.operand(dst, groups, 256)
    codes = torch.zeros(2, 128, 256, dtype=torch.float8_e4m3fn)
    scales = torch.ones(2, 1, 2)

    def launch(left, right, out, ids, *, recipe):
        assert recipe == (1, 128, 128)
        assert right[0] is codes and right[1] is scales
        assert left[1].stride() == (1, 256) and ids is groups
        assert out.shape == (256, 128) and out.dtype == torch.bfloat16
        out.fill_(2)

    monkeypatch.setattr(dx, "_backend", lambda: launch)
    assert (dx.grouped_dx(a, codes, scales, groups) == 2).all()


@pytest.mark.parametrize(
    "change",
    ["version", "storage", "stride", "parameter", "module", "dictionary", "bank", "adapter", "trainable", "mode"],
)
def test_replay_guard(change):
    backbone = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Linear(16, 16)
    layer.mlp.weight.requires_grad_(False)
    layer.mlp._halo_fp8_experts = object()
    backbone.layers = torch.nn.ModuleList([layer])
    adapter = SimpleNamespace(
        active_adapters=["default"], disable_adapters=False, merged=False, scaling={"default": 2.0}
    )
    guard = ReplayBindings(backbone, (adapter,))
    assert guard.matches() and guard.already_training()
    with torch.no_grad():
        layer.mlp.bias.add_(1.0)
        assert guard.matches()
        w = layer.mlp.weight
        if change == "version":
            w.add_(1.0)
        elif change == "storage":
            w.data = w.detach().clone()
        elif change == "stride":
            w.data = w.detach().T
        elif change == "parameter":
            layer.mlp.weight = torch.nn.Parameter(w.detach(), requires_grad=False)
        elif change == "module":
            layer.mlp = torch.nn.Linear(16, 16)
        elif change == "dictionary":
            layer.mlp._parameters = layer.mlp._parameters.copy()
        elif change == "bank":
            layer.mlp._halo_fp8_experts = object()
        elif change == "adapter":
            adapter.scaling["default"] = 1.0
        elif change == "trainable":
            w.requires_grad_(True)
        elif change == "mode":
            layer.mlp.eval()
            assert not guard.already_training() and not guard.matches()
            layer.train()
            assert guard.matches() and guard.already_training()
            layer.train = lambda mode: layer
            assert guard.matches() and not guard.already_training()
            return
    assert not guard.matches()


@pytest.mark.parametrize("shared", [True, False])
def test_qkv_keeps_individual_cast_gradients(shared):
    torch.manual_seed(711)
    layer = torch.nn.Module()
    layer.attention_type = "sliding_attention"
    attn = layer.self_attn = torch.nn.Module()
    attn._inkling_wave5_fused = True
    modules = []
    for name, n in zip(("q_proj", "k_proj", "v_proj"), (96, 32, 32), strict=True):
        p = torch.nn.Module()
        setattr(attn, name, p)
        linear = p.linear = torch.nn.Module()
        linear._inkling_wave5_fused = True
        linear.base_layer = torch.nn.Linear(64, n, bias=False, dtype=torch.bfloat16).requires_grad_(False)
        modules.append(linear)
    assert prepare_qkv([layer]) == 1
    pack = attn._inkling_qkv
    assert prepare_qkv([layer]) == 1 and attn._inkling_qkv is pack
    x = torch.randn(2, 16, 64, requires_grad=True)
    inputs = [(x if shared else x + i).bfloat16() for i in range(3)]
    with shared_qkv(attn, shared):
        actual = [base_projection(m, m.base_layer, z) for m, z in zip(modules, inputs, strict=True)]
    expected = [m.base_layer(z) for m, z in zip(modules, inputs, strict=True)]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    upstream = [torch.randn_like(y) for y in expected]
    torch.testing.assert_close(
        torch.autograd.grad(actual, x, upstream, retain_graph=True),
        torch.autograd.grad(expected, x, upstream),
        atol=0,
        rtol=0,
    )
    modules[0].base_layer.weight.add_(1)
    prepare_qkv([layer])
    assert attn._inkling_qkv is not pack


def test_admission_rejects_rescaling_and_nonfinite_values(monkeypatch):
    monkeypatch.setattr(inkling_mini.options, "w6_close", True)
    x = torch.randn(64, 32)
    assert _admit_tensor(x, x.clone()) and _admit_tensor(x * 0, x * 0)
    assert not _admit_tensor(x, x * 1.01)
    assert not _admit_tensor(x, x * float("nan"))
    assert not _admit_tensor(x, -x)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
