"""BF16 expert checkpoint policies on three visits to one Mini layer."""

import json
import math
from collections import Counter
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels.inkling_mini import MiniKernelOptions
from halo.kernels.inkling_retention import head_reserve, tape_budget
from halo.kernels.inkling_triton_kernels_v5 import _FusionScope
from halo.kernels.inkling_visits import _visit_order, supports_bf16_regions
from tests.common.inkling2 import tiny_inkling2_loop_config
from tests.common.parallelism import single_process_ep_config


def _layer():
    config = tiny_inkling2_loop_config().text_config
    block = Inkling2LoopSparseMoeBlock(config).bfloat16()
    mlp = EPInkling2LoopMoELayer(block, single_process_ep_config(config.n_routed_experts)).requires_grad_(False)
    for weight in (mlp.gate_up_proj, mlp.down_proj):
        torch.nn.init.normal_(weight, std=0.1)
    mlp._use_grouped_mm = True
    return SimpleNamespace(
        mlp=mlp,
        training=True,
        gradient_checkpointing=True,
        _gradient_checkpointing_func=partial(checkpoint, use_reentrant=True, preserve_rng_state=False),
    )


@pytest.mark.parametrize(
    ("mode", "gate", "down", "external"),
    [("full", 3, 3, 3), ("selective", 6, 6, 3), ("hybrid", 3, 6, 3), ("gate", 3, 6, 6), ("experts", 3, 3, 6)],
)
@pytest.mark.parametrize("skew", [False, True])
def test_three_bf16_visits_keep_exact_gradients(monkeypatch, mode, gate, down, external, skew):
    torch.manual_seed(722)
    layer = _layer()
    mlp = layer.mlp
    assert supports_bf16_regions([layer])
    calls = Counter()

    def cpu_product(x, weight, *, offs):
        name = "gate" if weight.data_ptr() == mlp.gate_up_proj.data_ptr() else "down"
        calls[name if weight.is_contiguous() else name + "_dx"] += 1
        groups = x.split(offs.diff(prepend=offs.new_zeros(1)).tolist())
        return torch.cat([rows @ matrix for rows, matrix in zip(groups, weight, strict=True)])

    monkeypatch.setattr(torch.nn.functional, "grouped_mm", cpu_product)
    h = mlp.hidden_dim
    x = torch.randn(7, h, dtype=torch.bfloat16, requires_grad=True)
    a = (torch.randn(h, 16, dtype=x.dtype) * 0.03).requires_grad_()
    b = (torch.randn(16, h, dtype=x.dtype) * 0.03).requires_grad_()
    weights = torch.rand(3, len(x), 2, requires_grad=True)
    ids = torch.stack([(torch.arange(len(x))[:, None] + torch.arange(2) + i) % 5 for i in range(3)])
    if skew:
        # All tokens choose the same pair. The other experts receive zero rows.
        ids[:] = torch.tensor([0, 1])
    dy = torch.randn_like(x)

    def body(tokens, experts, scores):
        calls["body"] += 1
        projected = tokens + (tokens @ a) @ b
        return tokens + mlp._compute_experts_grouped(projected, experts, scores, x.dtype, recv_counts=None)

    def run(**policy):
        calls.clear()
        leaves = (x, a, b, weights)
        for t in leaves:
            t.grad = None
        with _visit_order([layer], **policy):
            y = x
            for index in range(3):
                y = layer._gradient_checkpointing_func(body, y, ids[index], weights[index])
            y.backward(dy)
        assert "_compute_experts_grouped" not in vars(mlp)
        return [y.detach(), *(t.grad for t in leaves)]

    expected = run()
    assert calls == {"body": 6, "gate": 6, "down": 6, "gate_dx": 3, "down_dx": 3}
    visits = set(range(3))
    actual = run(
        skip=visits if mode in {"full", "selective", "hybrid"} else (),
        selective=visits if mode in {"selective", "hybrid"} else (),
        memo=visits if mode in {"gate", "experts", "hybrid"} else (),
        tape_modes=dict.fromkeys(visits, mode),
    )
    assert calls == {"body": external, "gate": gate, "down": down, "gate_dx": 3, "down_dx": 3}
    for got, ref in zip(actual, expected, strict=True):
        assert ref.isfinite().all() and ref.count_nonzero()
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))


def test_bf16_regions_require_frozen_unpacked_experts_and_restore_on_failure():
    layer = _layer()
    mlp = layer.mlp
    with pytest.raises(RuntimeError, match="capture failed"), _visit_order([layer], selective={0}):
        assert "_compute_experts_grouped" in vars(mlp)
        raise RuntimeError("capture failed")
    assert "_compute_experts_grouped" not in vars(mlp)
    mlp.down_proj.requires_grad_(True)
    assert not supports_bf16_regions([layer])
    mlp.down_proj.requires_grad_(False)
    mlp._frozen_formats = {"down_proj": "mxfp8"}
    assert not supports_bf16_regions([layer])
    mlp._frozen_formats.clear()
    mlp._expert_lora_attrs = frozenset({"gate_up_proj"})
    assert not supports_bf16_regions([layer])


def test_default_exact_admission_and_opt_in(monkeypatch):
    for option in (
        "FP8_MOE_MODE",
        "FP8_MOE",
        "DENSE_FP8",
        "W6_ALLCLOSE",
        "W8_CHUNKED_LM_HEAD",
        "W9_POLICY",
        "PACKED_GEMM",
        "LOOP_GRAPH",
        "BATCH_FLEX",
        "SM90_TILE",
    ):
        monkeypatch.delenv("HALO_OPT_INKLING_" + option, raising=False)
    monkeypatch.delenv("HALO_INKLING_FP8", raising=False)
    strict = MiniKernelOptions(True)
    assert not any((strict.fp8_moe, strict.dense_fp8, strict.w6_close, strict.batch_flex))
    assert strict.w8_chunked_head and strict.w13_head_graph
    assert strict.sm90_tile == "stock" and strict.w9_policy == "visits"
    monkeypatch.setenv("HALO_OPT_INKLING_FP8_MOE_MODE", "full")
    assert not MiniKernelOptions(True).fp8_moe
    monkeypatch.setenv("HALO_INKLING_FP8", "1")
    fp8 = MiniKernelOptions(True)
    assert fp8.fp8_moe and fp8.w6_close and fp8.w8_chunked_head
    assert not MiniKernelOptions(False).fp8_moe


def test_fusion_fallback_retains_only_adapters():
    adapter, other = torch.nn.Linear(2, 2), torch.nn.Identity()
    scope = _FusionScope((adapter, other), (adapter,))
    assert scope.narrow_to_adapters()
    with scope():
        assert adapter._inkling_wave5_fused and not hasattr(other, "_inkling_wave5_fused")
    assert not scope.narrow_to_adapters()
    assert not getattr(adapter, "_inkling_wave5_fused", False)


@pytest.mark.parametrize("tokens", [1024, 2048, 4096, 8192, 16384, 20480, 32768])
@pytest.mark.parametrize("free,total,fraction", [(75, 132, 1.0), (72, 132, 0.5), (10, 75, 1.0), (1, 75, 1.0)])
def test_memory_limits_include_external_load_and_peak(monkeypatch, tokens, free, total, fraction):
    gib = 1 << 30
    caps = {"sm_major": 9, "sm_minor": 0, "sm_count": 132, "free_bytes": free * gib, "total_bytes": total * gib}
    monkeypatch.setenv("HALO_HARDWARE_CAPS_OVERRIDE", json.dumps(caps))
    inactive = 71 << 20
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {"inactive_split_bytes.all.current": inactive})
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 54 * gib)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 50 * gib)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 51 * gib)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: fraction)
    limit = min(int(total * gib * fraction), (free + 54) * gib - math.ceil(total * gib / 10)) - inactive
    for tiled in (False, True):
        reserve = head_reserve(tokens, 200058, tiled, False)
        peak = 55 * gib
        expected = max(0, limit - max(peak, 50 * gib + reserve))
        assert tape_budget(None, peak, reserve) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
