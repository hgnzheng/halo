"""Focused Gemma EP8 CPU tests. The compiler targets SM90 without a CUDA driver."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import triton
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRouter
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed import fsdp
from halo.distributed.expert_parallel.moe_layer import backward_overlap
from halo.kernels import gemma4_fused_ops, gemma4_ragged_wgrad, moe_route_sort
from halo.kernels.gemma4_compact_ce import CompactLinearCE
from halo.model_loading.liger import gemma4_decoder
from halo.models.attention import sdpa_flex_sliding as sliding


@pytest.mark.parametrize("rows", [1024, 2047, 2048, 2049, 4096])
def test_bf16_router_rounding_and_backward(rows, monkeypatch):
    torch.manual_seed(rows)
    config = SimpleNamespace(hidden_size=48, rms_norm_eps=1e-6, num_experts=128, top_k_experts=8)
    router = Gemma4TextRouter(config).bfloat16()
    with torch.no_grad():
        router.scale.normal_(1, 0.5)
        router.per_expert_scale.normal_(1, 0.2)
    x = torch.randn(rows, 48, dtype=torch.bfloat16, requires_grad=True)
    params = (x, *router.parameters())
    dy = torch.randn(rows, 8)
    probs, weights, ids = router(x)
    expected = torch.autograd.grad(weights, params, dy)
    folded = torch.nn.functional.rms_norm(x, (48,), router.scale * router.scalar_root_size, router.eps)
    wrong = router.proj(folded).float().topk(8).indices
    assert (wrong.sort().values != ids.sort().values).any()

    # Install the actual wrapper in a private class. Only the CUDA launch is emulated.
    class LocalRouter(Gemma4TextRouter):
        pass

    from transformers.models.gemma4 import modeling_gemma4  # noqa: PLC0415

    monkeypatch.setattr(modeling_gemma4, "Gemma4TextRouter", LocalRouter)
    monkeypatch.setattr(modeling_gemma4, "_halo_gemma4_router_patched", False, raising=False)
    monkeypatch.setattr(gemma4_decoder, "gemma4_rope_enabled", lambda: False)
    monkeypatch.setattr(gemma4_decoder, "gemma4_router_enabled", lambda: True)
    assert gemma4_decoder.patch_gemma4_decoder_opts()

    def scale(w, idx, s, out, *args, **kwargs):
        out.copy_(w * s[idx])

    with (
        patch.object(torch.Tensor, "is_cuda", True),
        patch.object(gemma4_fused_ops, "_selected_scale_kernel", SimpleNamespaceKernel(scale)) as kernel,
    ):
        actual, wt, chosen = LocalRouter.forward(router, x)
        assert kernel.called
    for a, b in ((actual, probs), (wt, weights), (chosen, ids)):
        assert torch.equal(a, b)
    for got, want in zip(torch.autograd.grad(wt, params, dy), expected, strict=True):
        torch.testing.assert_close(got, want, atol=0, rtol=0)


class SimpleNamespaceKernel:
    def __init__(self, fn):
        self.fn = fn
        self.called = False

    def __getitem__(self, grid):
        self.called = True
        return self.fn


@pytest.mark.parametrize("rows", [1, 7, 8, 15, 16, 17, 25, 33])
@pytest.mark.parametrize("mean", [False, True])
def test_loss_tiles_pad_only_dw(rows, mean):
    import liger_kernel.ops.cross_entropy as ce  # noqa: PLC0415

    torch.manual_seed(rows)
    x = torch.randn(rows, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(80, 16, dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(80, (rows,))
    scored = []

    def fake_ce(**kwargs):
        z, targets = kwargs["X_ptr"], kwargs["Y_ptr"]
        scored.extend(targets.tolist())
        assert z.shape == (len(targets), 80)
        logits = z.float()
        cap = (logits / kwargs["softcap"]).tanh()
        p = (cap * 30).softmax(-1)
        den = rows if mean else 1
        kwargs["loss_ptr"].copy_(-p[torch.arange(len(targets)), targets].log() / den)
        kwargs["token_accuracy_ptr"].copy_(p.argmax(1) == targets)
        p[torch.arange(len(targets)), targets] -= 1
        z.copy_(p * (1 - cap.square()) / den)

    with (
        patch.object(ce, "liger_cross_entropy_kernel", SimpleNamespaceKernel(fake_ce)),
        patch.object(torch, "mm", wraps=torch.mm) as mm,
        patch.object(torch, "addmm", wraps=torch.addmm) as addmm,
    ):
        val, acc = CompactLinearCE.apply(x, w, y, 30, 2, mean, True, False)
        assert scored == y.tolist()
        assert all(c.args[1].shape[0] % 8 == 0 for c in mm.call_args_list if c.kwargs["out"].shape == w.shape)
        assert all(c.args[2].shape[0] % 8 == 0 for c in addmm.call_args_list)
    gx, gw = torch.autograd.grad(val, (x, w))
    with torch.no_grad():
        # Compare against unpadded tiles, keeping BF16 rounding between additions.
        chunk = min(rows, triton.next_power_of_2(triton.cdiv(rows, 3)))
        losses, dx, dw, accuracy = [], [], None, []
        for part, target in zip(x.split(chunk), y.split(chunk), strict=True):
            z = part @ w.T
            loss, hit = torch.empty(len(part)), torch.empty(len(part))
            fake_ce(X_ptr=z, Y_ptr=target, softcap=30, loss_ptr=loss, token_accuracy_ptr=hit)
            losses.append(loss)
            accuracy.append(hit)
            dx.append(z @ w)
            dw = z.T @ part if dw is None else torch.addmm(dw, z.T, part)
        torch.testing.assert_close(val, torch.cat(losses).sum())
        torch.testing.assert_close(acc, torch.cat(accuracy).mean())
        torch.testing.assert_close(gx, torch.cat(dx), atol=0, rtol=0)
        torch.testing.assert_close(gw, dw, atol=0, rtol=0)


def test_static_contract_and_media_guard(monkeypatch):
    monkeypatch.delenv("HALO_OPT_GEMMA4_STATIC_TEXT_ONLY", raising=False)
    assert fsdp._static_text_contract(None, text_only=True)
    assert not fsdp._static_text_contract(None)
    monkeypatch.setenv("HALO_OPT_GEMMA4_STATIC_TEXT_ONLY", "0")
    assert not fsdp._static_text_contract(None, text_only=True)
    mesh = SimpleNamespace(ndim=1, device_type="cpu", get_group=lambda dim=None: None, size=lambda: 8)
    with patch.object(fsdp.dist, "all_reduce", lambda votes, group: votes.fill_(3)), pytest.raises(ValueError):
        fsdp._static_text_contract(mesh)

    class Composite(torch.nn.Module):
        def forward(self, x, pixel_values=None):
            return x if pixel_values is None else self.vision_tower(x)

    backbone = Composite()
    backbone.vision_tower = torch.nn.Linear(8, 8)
    backbone.language_model = torch.nn.Linear(8, 8)
    isolated = []
    empty = fsdp.IdentityParamSet()
    with patch.object(fsdp, "is_global_main_process", return_value=False):
        fsdp._isolate_media_towers(
            backbone, backbone.language_model, mesh, lambda mod, reserved: isolated.append(mod), empty, empty, True
        )
    assert isolated == [backbone.vision_tower]
    x = torch.ones(1, 8)
    assert backbone(x) is x
    for media_call in (lambda: backbone(x, x), lambda: backbone(x, pixel_values=x), lambda: backbone.vision_tower(x)):
        with pytest.raises(ValueError, match="text-only"):
            media_call()


def test_bf16_gradient_warmup_is_once_per_geometry(monkeypatch):
    monkeypatch.setattr(backward_overlap, "_warmed", set())
    with patch.object(backward_overlap, "ragged_wgrad") as launch:
        for _ in range(30):
            backward_overlap.warm_bf16_wgrad(torch.device("cpu"), 2816, 704)
        assert [(a.shape[1], b.shape[1]) for a, b, _ in (c.args for c in launch.call_args_list)] == [
            (704, 2816),
            (2816, 1408),
        ]


def test_mask_cache_boundaries_and_ownership():
    cache = sliding._cached_band
    cache.cache_clear()
    stream = object()
    with torch.inference_mode():
        first = cache(8, 4, torch.device("cpu"), stream)
    assert not first.is_inference()
    assert cache(8, 4, torch.device("cpu"), stream) is first
    assert cache(8, 4, torch.device("cpu"), object()) is not first
    row = torch.arange(8)
    delta = row[:, None] - row
    assert torch.equal(first, (delta >= 0) & (delta < 4))
    assert not torch.equal(cache(8, 3, torch.device("cpu"), stream), first)
    assert cache.cache_info().currsize == 2
    cache.cache_clear()


@pytest.mark.parametrize("k,n,bm,bn", [(704, 2816, 64, 128), (2816, 1408, 128, 128)])
def test_compile_sm90(k, n, bm, bn):
    tiles = gemma4_ragged_wgrad._dw_tiles
    assert tiles(k, n, fp8=False, hopper=True) == (bm, bn, 32)
    assert tiles(k, n, fp8=False, hopper=False) == (64, 64, 32)
    assert tiles(k, n, fp8=True, hopper=True) == (64, 64, 128)
    d = {"K": k, "N": n, "X_ROW": k, "X_COL": 1, "D_ROW": n, "D_COL": 1, "BM": bm, "BN": bn, "BR": 32, "FP8": False}
    kernel = gemma4_ragged_wgrad._ragged_dw
    sig = dict(zip(kernel.arg_names, ["*bf16", "*bf16", "*i32", "*bf16"] + ["constexpr"] * len(d), strict=True))
    src = ASTSource(fn=kernel, signature=sig, constexprs=d, attrs={(i,): [["tt.divisibility", 16]] for i in range(4)})
    binary = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 8 if bm == 128 else 4})
    assert "wgmma.mma_async" in binary.asm["ptx"]
    assert binary.asm["cubin"].startswith(b"\x7fELF")
    assert binary.metadata.shared <= 49152


def _interpret():
    torch.manual_seed(314)
    for rows, align in ((1, 1), (127, 1), (128, 128), (257, 1), (259, 128)):
        ids = torch.randint(-12, 18, (rows, 8))
        ids[0] = torch.tensor([15, -1, 2, 2, 0, -1, 1, 9])
        ids[1:3] = -1
        # Unique, exactly representable weights isolate placement from interpreter cast rounding.
        rw = (torch.arange(ids.numel(), dtype=torch.int16) + 0x3400).view(torch.bfloat16).reshape_as(ids).float()
        groups = [(ids.flatten() == i).nonzero().flatten() for i in range(16)]
        counts = [triton.cdiv(g.numel(), align) * align for g in groups]
        capacity = sum(counts) + 128 if align > 1 else None
        idx, sw, experts, ends, inv, dest = moe_route_sort.route_slots(
            ids, rw, 16, counts, packed=True, alignment=align, capacity=capacity
        )
        assert not dest.numel()
        assert ends.tolist() == torch.tensor(counts).cumsum(0).tolist()
        ref = torch.full_like(ids, idx.numel())
        pos = 0
        for i, (g, count) in enumerate(zip(groups, counts, strict=True)):
            sl = slice(pos, pos + g.numel())
            assert torch.equal(idx[sl], g) and (experts[sl] == i).all()
            assert torch.equal(sw[sl], rw.flatten()[g].bfloat16())
            ref.flatten()[g] = torch.arange(pos, pos + g.numel())
            pos += count
        assert torch.equal(inv, ref.sort(1).values)
    # EP2 and EP8 also need the inverse in original slot order for routing gradients.
    for local in (16, 64):
        ids = torch.randint(-1, local + 1, (259, 8))
        ids[127:129] = torch.tensor([local - 1, 1, -1, 1, local, 0, 0, -1])
        valid = (ids >= 0) & (ids < local)
        counts = torch.bincount(ids[valid], minlength=local)
        weights = torch.randn_like(ids, dtype=torch.float32)
        tok, sw, group, ends, inv, dest = moe_route_sort.route_slots(ids, weights, local, counts.tolist())
        slots = ids.masked_fill(~valid, local).flatten().argsort(stable=True)[: counts.sum()]
        expected = torch.full_like(ids.flatten(), slots.numel())
        expected[slots] = torch.arange(slots.numel())
        assert torch.equal(dest, expected)
        assert torch.equal(inv, expected.view_as(ids).sort(1).values)
        assert torch.equal(ends, counts.cumsum(0))
        assert torch.equal(tok, slots // 8)
        assert torch.equal(sw, weights.flatten()[slots])
        assert torch.equal(group, ids.flatten()[slots])
    for bm in (64, 128):
        k, n = bm + 3, 131
        x = torch.randint(-2, 3, (70, k)).float()
        dy = torch.randint(-2, 3, (70, n)).float()
        ends = torch.tensor([0, 33, 33, 70], dtype=torch.int32)
        out = x.new_empty(4, k, n)
        gemma4_ragged_wgrad._ragged_dw[(2, 2, 4)](
            x, dy, ends, out, k, n, k, 1, n, 1, bm, 128, 32, False, num_warps=8 if bm == 128 else 4
        )
        for bank, lo, hi in zip(out, [0, 0, 33, 33], ends.tolist(), strict=True):
            assert torch.equal(bank, x[lo:hi].T @ dy[lo:hi])


def test_interpreted_kernels():
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "interpret"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1"),
        check=True,
    )


@pytest.mark.parametrize("batch,seq", [(1, 1024), (1, 2048), (4, 1024), (2, 2048), (1, 4096)])
def test_static_budget_preserves_reserve(batch, seq):
    from halo.trainers.parallelism.gemma4_activations import activation_plan  # noqa: PLC0415

    t = batch * seq
    # Check the transition from plain checkpoints to exchange replay independently.
    fixed = (32 << 30) + t * (384 << 10) + 2 * t * seq + (704 << 20)
    fixed += 5 * 16 * t * seq * (6 if 16 * t * seq <= 128 << 20 else 2)
    minimum = fixed + 30 * t * 58368
    for gib in range(35, 71):
        plan = activation_plan(batch, seq, gib << 30)
        limit = (gib << 30) * 31 // 32
        assert plan.replay_ep == (minimum <= limit)
        if not plan.replay_ep:
            assert plan.retained == plan.expert_bytes == plan.head_bytes == 0
            assert 0 < plan.uncached_layers <= 30
            delta = t * (58368 - 2816 * 2)
            assert plan.projected_bytes == minimum - plan.uncached_layers * delta
            assert plan.projected_bytes + delta > limit
            assert plan.projected_bytes <= limit or plan.uncached_layers == 30
            continue
        assert plan.projected_bytes <= limit
        assert 8 * t * 14080 <= plan.expert_bytes <= 16 * t * 14080
        if plan.retained < 30:
            assert plan.expert_bytes == 10 * t * 14080
    if t <= 2048:
        assert backward_overlap.expert_retention(
            13 * t, 2816, 704, False, (plan.expert_bytes, 70 << 30), 44 << 30, 48 << 30
        ) == (False, False)


@pytest.mark.parametrize("explicit", [True, False])
def test_global_causal_forward_backward(explicit):
    torch.manual_seed(8)
    q = torch.randn(2, 4, 8, 16, requires_grad=True)
    k, v = (torch.randn(2, 2, 8, 16, requires_grad=True) for _ in range(2))
    allowed = torch.ones(8, 8, dtype=torch.bool).tril()
    mask = allowed.expand(2, 1, 8, 8) if explicit else None
    out = sliding._matmul_global_attention(q, k, v, mask, 0.5, True)
    score = (q @ k.repeat_interleave(2, 1).transpose(-1, -2)) * 0.5
    ref = (score.masked_fill(~allowed, -torch.inf).softmax(-1) @ v.repeat_interleave(2, 1)).transpose(1, 2)
    torch.testing.assert_close(out, ref)
    dy = torch.randn_like(ref)
    torch.testing.assert_close(torch.autograd.grad(out, (q, k, v), dy), torch.autograd.grad(ref, (q, k, v), dy))


def test_trace_partitions_overlaps_without_double_counting():
    from scripts.profiling.gemma4_step import summarize  # noqa: PLC0415

    def span(name, start, duration, kind="user_annotation", pid=1):
        return {
            "pid": pid,
            "tid": 1,
            "cat": kind,
            "name": name,
            "ph": "X",
            "ts": start * 1000,
            "dur": duration * 1000,
            "args": {"device": 0},
        }

    trace = {
        "traceEvents": [
            span("test.step.6", 0, 10),
            span("ep_dispatch", -1, 7),
            span("ep.dispatch", 1, 3),
            span("aten::item", 4, 3, "cpu_op"),
            span("cudaStreamSynchronize", 5, 1, "cuda_runtime"),
            span("cudaDeviceSynchronize", 0, 10, "cuda_runtime", 2),
            span("work", 2, 2, "kernel"),
            span("more", 3, 1, "kernel"),
            span("last", 9, 4, "kernel"),
        ]
    }
    meta = {"step": 6, "device": 0, "point": "example", "rank": 0, "head": "test", "row": "test", "world_size": 8}
    data = summarize(trace, meta)
    assert data["host_active_ms"] == {"dispatch": 6, "aten::item": 3, "cudaStreamSynchronize": 1}
    assert data["idle_device_ms_by_host_activity"] == {
        "dispatch": 2,
        "aten::item + dispatch": 1,
        "aten::item + cudaStreamSynchronize + dispatch": 1,
        "aten::item": 1,
        "unclassified": 2,
    }
    assert data["idle_device_ms"] == sum(data["idle_device_ms_by_host_activity"].values()) == 7
    assert data["components"]["other"]["solo_device_ms"] == 3
    assert data["dependencies"]["exposed_critical_path_ms"] is None


def test_text_only_real_gemma_fsdp(tmp_path, monkeypatch):
    import torch.distributed as dist  # noqa: PLC0415
    from torch.distributed.device_mesh import init_device_mesh  # noqa: PLC0415
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration  # noqa: PLC0415

    from tests.common.models import TINY_GEMMA4_MOE_CONFIG  # noqa: PLC0415

    monkeypatch.delenv("HALO_OPT_GEMMA4_STATIC_TEXT_ONLY", raising=False)
    vision = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "patch_size": 4,
        "position_embedding_size": 16,
        "pooling_kernel_size": 1,
    }
    text = {**TINY_GEMMA4_MOE_CONFIG, "hidden_size_per_layer_input": 0, "tie_word_embeddings": True}
    torch.manual_seed(8)
    model = Gemma4ForConditionalGeneration(
        Gemma4Config(text_config=text, vision_config=vision, tie_word_embeddings=True)
    ).train()
    x = torch.tensor([[6, 7, 8, 9, 10, 11]])

    def step():
        logits = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False).logits
        logits.sum().backward()
        return logits.detach(), fsdp.to_local(model.get_input_embeddings().weight.grad).detach().clone()

    want = step()
    model.zero_grad(set_to_none=True)
    model._halo_gemma4_text_only = True
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        mesh = init_device_mesh("cpu", (1,))
        fsdp.apply_fsdp2_per_layer(model, mesh, fsdp.MixedPrecisionPolicy(), False, fsdp.IdentityParamSet())
        assert isinstance(model.model.vision_tower, fsdp.FSDPModule)
        assert isinstance(model.model.embed_vision, fsdp.FSDPModule)
        assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
        torch.testing.assert_close(step(), want, rtol=0, atol=0)
        assert all(p.grad is None for p in model.model.vision_tower.parameters())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__" and sys.argv[1:] == ["interpret"]:
    _interpret()
    raise SystemExit(0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
