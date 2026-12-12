"""Parity of the optional GPU kernels against the native Halo training paths."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from trl.trainer.utils import entropy_from_logits

from halo.kernels.fused_glu import GluCombine
from halo.kernels.gemma4_fused_ops import (
    _FusedTopKSoftmaxScale,
    gemma4_fused_apply_rotary_pos_emb,
)
from halo.kernels.gemma4_graph import DenseGraphPool
from halo.kernels.global_masked_softmax import (
    fused_fp32_score_masked_softmax,
    fused_masked_softmax_cast,
)
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.lowp.gemma4_dense import _Projection, _SharedGeGLU
from halo.kernels.moe_fused_tail import fused_packed_glu_down, fused_packed_glu_down_unpermute
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from halo.kernels.sft_metrics import fused_sft_metrics
from halo.model_loading.liger.gemma4_flce import _compute_gemma4_fused_loss
from halo.models.attention import sdpa_flex_sliding as sliding
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from halo.trainers.sft import _record_loss_metrics
from tests.common.harness import gpu_test_main


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sliding_interval_scan_matches_db5cca3f(device, monkeypatch):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setenv("HALO_OPT_FAST_SLIDING_MASK", "1")
    # Nonunit key stride, an entirely empty query, and intervals spanning a key-tile boundary.
    keys = torch.arange(2305, device=device)
    starts = torch.tensor([[0, 5, 1021], [47, 111, 2133]], device=device)
    ends = torch.tensor([[-1, 2217, 1024], [1199, 111, 2304]], device=device)
    backing = torch.zeros(2, 1, 3, 4610, dtype=torch.bool, device=device)
    mask = backing[..., ::2]
    mask[:, 0] = (starts[..., None] <= keys) & (keys <= ends[..., None])
    actual = sliding._mask_intervals(mask)
    for b in range(mask.shape[0]):
        expected = sliding.key_intervals(mask[b, 0])
        for bounds, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(bounds[b], reference, rtol=0, atol=0)
    holey = mask.clone()
    holey[1, 0, 0, 1024] = False
    assert sliding._mask_intervals(holey) is None
    assert sliding._attention_masks(holey) is None


def test_batched_block_mask_preserves_each_padded_interval():
    first = torch.zeros((2, 135), dtype=torch.int32)
    last = torch.arange(135, dtype=torch.int32).repeat(2, 1)
    first[1, 67:] = 67
    first[0, :10] = 135
    last[0, :10] = -1
    batched = sliding._interval_block_mask(first, last, 135)
    q, k = torch.arange(256)[:, None], torch.arange(256)[None, :]
    for b in range(2):
        bounds = (first[b, :, None] <= k) & (k <= last[b, :, None])
        assert torch.equal(batched.mask_mod(b, 0, q, k), torch.nn.functional.pad(bounds, (0, 0, 0, 121)))
        single = sliding.interval_block_mask(first[b], last[b], 135)
        for name in ("kv_indices", "kv_num_blocks", "full_kv_indices", "full_kv_num_blocks"):
            assert torch.equal(getattr(batched, name)[b], getattr(single, name)[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlexAttention")
@pytest.mark.parametrize(("batch", "dim"), [(3, 64), (8, 256)])
def test_sliding_batched_flex_outputs_and_gqa_gradients(monkeypatch, batch, dim):
    length = 267
    p = torch.arange(length, device="cuda")
    dense = ((p[:, None] >= p) & (p[:, None] - p < 145)).expand(batch, 1, -1, -1).clone()
    dense[0, :, :, :17] = False
    dense[1, :, 154:, :154] = False
    dense[2, :, 231:] = False
    gen = torch.Generator(device="cuda").manual_seed(203)
    tensors = [
        torch.randn(batch, heads, length, dim, device="cuda", dtype=torch.bfloat16, generator=gen)
        for heads in (4, 2, 2)
    ]
    dy = torch.randn(batch, length, 4, dim, device="cuda", dtype=torch.bfloat16, generator=gen)

    def run(value):
        monkeypatch.setenv("HALO_OPT_FAST_SLIDING_MASK", value)
        monkeypatch.setenv("HALO_OPT_BATCHED_SLIDING_FLEX", value)
        blocks = sliding._attention_masks(dense.clone())
        assert isinstance(blocks, list) == (value == "0")
        qkv = [tensor.detach().requires_grad_() for tensor in tensors]
        out = sliding._block_sparse_attention(*qkv, blocks, scaling=0.125)
        return [out, *torch.autograd.grad(out, qkv, dy)]

    reference = run("0")
    fast = run("1")
    torch.testing.assert_close(fast[0], reference[0], rtol=0, atol=0)
    for tensor, expected in zip(fast[1:], reference[1:], strict=True):
        torch.testing.assert_close(tensor, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_sft_metric_dispatch_and_training_graph(monkeypatch, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("HALO_OPT_FUSED_SFT_METRICS", "1")
    generator = torch.Generator().manual_seed(43)
    logits = torch.randn((2, 9, 4099), generator=generator, device="cpu").to(device=device, dtype=dtype)
    # Virtual prefix, noncontiguous shift and a cross-tile argmax tie.
    logits[:, 1, 4098] = logits[:, 1, 3] = 20.0
    labels = torch.tensor([[0, 3, -100, 4, 2, -100, 1, 4], [0, 4098, -100, 7, 1, 2, 6, -100]], device=device)
    logits.requires_grad_()
    shifted_logits, targets = logits[:, 1:-1], labels[:, 1:]
    mask = targets != -100
    reference_entropy = (entropy_from_logits(shifted_logits) * mask).sum()
    reference_hits = ((shifted_logits.argmax(-1) == targets) & mask).sum()
    sums = fused_sft_metrics(shifted_logits.detach(), targets, -100)
    assert (sums is not None) == (device == "cuda" and dtype == torch.float32)
    metrics = Mock()
    inputs = {"input_ids": labels}
    loss = torch.nn.functional.cross_entropy(shifted_logits.flatten(0, 1).float(), targets.flatten())
    (expected_grad,) = torch.autograd.grad(loss, logits, retain_graph=True)
    _record_loss_metrics(metrics, SimpleNamespace(logits=logits), inputs, labels, None, training=True)
    fractions = {name: (n, d) for (name, n, d), _ in metrics.fraction.call_args_list}
    entropy_sum, tokens = fractions["entropy"]
    assert not entropy_sum.requires_grad
    torch.testing.assert_close(entropy_sum, reference_entropy, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(fractions["mean_token_accuracy"][0], reference_hits, rtol=0, atol=0)
    torch.testing.assert_close(tokens, mask.sum(), rtol=0, atol=0)
    loss.backward()
    torch.testing.assert_close(logits.grad, expected_grad, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_sft_vocab_and_fallbacks(monkeypatch):
    monkeypatch.setenv("HALO_OPT_FUSED_SFT_METRICS", "1")
    vocab = 262144
    logits = torch.zeros((1, 3, vocab), device="cuda")
    logits[:, 0, -1] = 0.0002
    labels = torch.tensor([[vocab - 1, 0, -100]], device="cuda")
    entropy, hits = fused_sft_metrics(logits, labels, -100)
    torch.testing.assert_close(entropy, (entropy_from_logits(logits) * (labels != -100)).sum(), rtol=2e-6, atol=2e-6)
    assert hits.item() == 2
    assert all(x.item() == 0 for x in fused_sft_metrics(logits, torch.full_like(labels, -100), -100))
    for pos in [0, 2]:
        for value in [float("inf"), -float("inf"), float("nan"), 1.0e8]:
            logits[:, pos, -1] = value
            assert fused_sft_metrics(logits, labels, -100) is None
            logits[:, pos, -1] = 0.0
    monkeypatch.setenv("HALO_OPT_FUSED_SFT_METRICS", "0")
    assert fused_sft_metrics(logits, labels, -100) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_items_in_batch", [None, 240])
@pytest.mark.parametrize("compact", [True, False])
def test_gemma4_flce_softcap_parity(monkeypatch, num_items_in_batch, compact):
    monkeypatch.setenv("HALO_OPT_GEMMA4_FLCE_COMPACT", "1" if compact else "0")
    g = torch.Generator(device="cuda").manual_seed(123)
    B, S, H, V = 2, 131, 256, 4096
    softcap = 30.0
    hidden = torch.randn((B, S, H), device="cuda", dtype=torch.bfloat16, generator=g)
    weight = (torch.randn((V, H), device="cuda", dtype=torch.bfloat16, generator=g) * 0.05)
    labels = torch.randint(0, V, (B, S), device="cuda", generator=g)
    labels[:, :60] = -100  # simulate train_on_completions_only prompt masking

    # Eager reference matching Gemma4ForConditionalGeneration.forward + ForCausalLMLoss
    h_ref = hidden.detach().clone().requires_grad_(True)
    w_ref = weight.detach().clone().requires_grad_(True)
    logits = torch.nn.functional.linear(h_ref, w_ref)
    logits = torch.tanh(logits / softcap) * softcap
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = labels[:, 1:].contiguous()
    if num_items_in_batch is not None:
        loss_ref = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100, reduction="sum"
        ) / num_items_in_batch
    else:
        loss_ref = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, V), shift_labels.view(-1), ignore_index=-100, reduction="mean"
        )
    valid = shift_labels != -100
    acc_ref = ((shift_logits.argmax(dim=-1) == shift_labels) & valid).sum().float() / valid.sum().float()
    loss_ref.backward()

    # Fused path
    h_fus = hidden.detach().clone().requires_grad_(True)
    w_fus = weight.detach().clone().requires_grad_(True)
    loss_fus, acc_fus = _compute_gemma4_fused_loss(
        h_fus, w_fus, labels, None, softcap=softcap, num_items_in_batch=num_items_in_batch, return_token_accuracy=True
    )
    loss_fus.backward()

    torch.testing.assert_close(loss_fus.float(), loss_ref.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(acc_fus.float(), acc_ref.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(h_fus.grad.float(), h_ref.grad.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w_fus.grad.float(), w_ref.grad.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gemma4_flce_all_ignored_safe():
    h = torch.randn((1, 16, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn((128, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.full((1, 16), -100, device="cuda", dtype=torch.long)
    loss, acc = _compute_gemma4_fused_loss(h, w, labels, None, softcap=30.0, num_items_in_batch=10)
    loss.backward()
    assert loss.item() == 0.0 and acc.item() == 0.0
    assert h.grad is not None and w.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("causal", [True, False])
def test_fused_global_masked_softmax_parity(causal):
    g = torch.Generator(device="cuda").manual_seed(77)
    B, KV, G, Q, K = 2, 2, 4, 129, 129
    scores = torch.randn((B, KV, G, Q, K), device="cuda", dtype=torch.float32, generator=g)
    pos = torch.arange(Q, device="cuda")
    if causal:
        allowed = None
        ref_mask = (pos[None] <= pos[:, None])[None, None, None]
    else:
        doc = pos >= 64
        ref_mask = ((doc[:, None] == doc[None]) & (pos[None] <= pos[:, None]))[None, None, None].expand(B, 1, 1, Q, K)
        allowed = ref_mask.contiguous()
    grad_out = torch.randn((B, KV, G, Q, K), device="cuda", dtype=torch.bfloat16, generator=g)

    s_ref = scores.detach().clone().requires_grad_(True)
    masked_ref = (s_ref * 0.5).masked_fill(~ref_mask, torch.finfo(torch.float32).min)
    p_ref = torch.softmax(masked_ref, dim=-1).to(torch.bfloat16)
    p_ref.backward(grad_out)

    s_got = scores.detach().clone().requires_grad_(True)
    p_got = fused_masked_softmax_cast(s_got, allowed, causal=causal, scale=0.5, out_dtype=torch.bfloat16)
    p_got.backward(grad_out)

    torch.testing.assert_close(p_got, p_ref, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(s_got.grad, s_ref.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("head_dim", "partial"), [(256, False), (512, True)])
def test_gemma4_fused_rope_parity(head_dim, partial):
    g = torch.Generator(device="cuda").manual_seed(91)
    x = torch.randn((2, 128, 8, head_dim), device="cuda", dtype=torch.bfloat16, generator=g, requires_grad=True)
    theta = torch.randn((2, 128, head_dim), device="cuda", dtype=torch.float32, generator=g)
    cos = torch.cos(theta).bfloat16()
    sin = torch.sin(theta).bfloat16()
    if partial:
        cos[..., 64:256] = 1.0
        cos[..., 320:] = 1.0
        sin[..., 64:256] = 0.0
        sin[..., 320:] = 0.0
    grad = torch.randn_like(x)

    x64 = x.detach().double().requires_grad_(True)
    y64 = (x64 * cos.double().unsqueeze(2)) + (
        torch.cat((-x64[..., head_dim // 2 :], x64[..., : head_dim // 2]), dim=-1) * sin.double().unsqueeze(2)
    )
    y64.backward(grad.double())

    y_got = gemma4_fused_apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    y_got.backward(grad)
    assert ((y_got.double() - y64).norm() / y64.norm()).item() < 3e-3
    assert ((x.grad.double() - x64.grad).norm() / x64.grad.norm()).item() < 3e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_adamw_bf16_pinned_staging_matches_unpooled():
    g = torch.Generator(device="cuda").manual_seed(77)
    base = [torch.randn((64, 64), device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(4)]
    p_pooled = [torch.nn.Parameter(t.clone()) for t in base]
    p_fresh = [torch.nn.Parameter(t.clone()) for t in base]
    names = [f"layer.{i}.weight" for i in range(4)]
    opt_pooled = AdamWBF16([{"params": p_pooled, "param_names": names}], lr=1e-3, weight_decay=0.01)
    opt_fresh = AdamWBF16([{"params": p_fresh, "param_names": names}], lr=1e-3, weight_decay=0.01)
    opt_fresh._pinned_staging = None
    for _ in range(3):
        grads = [torch.randn_like(t) for t in base]
        for p1, p2, gr in zip(p_pooled, p_fresh, grads, strict=True):
            p1.grad = gr.clone()
            p2.grad = gr.clone()
        opt_pooled.step()
        opt_fresh.step()
    for p1, p2 in zip(p_pooled, p_fresh, strict=True):
        assert torch.equal(p1.data, p2.data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_global_masked_softmax_constant_grad_is_zero():
    # Three equal keys round to 0.333984375 in bf16 (sum != 1); renormalized backward must stay zero.
    scores = torch.zeros((1, 1, 1, 1, 3), device="cuda", dtype=torch.float32, requires_grad=True)
    probs = fused_masked_softmax_cast(scores, None, causal=False, scale=1.0, out_dtype=torch.bfloat16)
    probs.backward(torch.ones_like(probs))
    assert scores.grad.abs().max().item() < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("batch,seq,window", [(1, 1024, 1024), (2, 1536, 512)])
def test_flash_sliding_documents_and_varlen_parity(batch, seq, window):
    if sliding._flash_attn_varlen_func is None:
        pytest.skip("flash_attn not installed")
    g = torch.Generator(device="cuda").manual_seed(103 + batch)
    heads, kv_heads, dim = 16, 8, 256
    q = (torch.randn((batch, heads, seq, dim), device="cuda", generator=g) * 0.25).bfloat16().requires_grad_()
    k = (torch.randn((batch, kv_heads, seq, dim), device="cuda", generator=g) * 0.25).bfloat16().requires_grad_()
    v = (torch.randn((batch, kv_heads, seq, dim), device="cuda", generator=g) * 0.25).bfloat16().requires_grad_()
    dy = torch.randn((batch, seq, heads, dim), device="cuda", dtype=torch.bfloat16, generator=g)

    pos = torch.arange(seq, device="cuda")
    masks = []
    for b in range(batch):
        split = seq // 2 + 17 * (b + 1)
        doc = (pos >= split).to(torch.int32)
        m = (pos[None] <= pos[:, None]) & (doc[None] == doc[:, None]) & ((pos[:, None] - pos[None]) < window)
        masks.append(m)
    mask = torch.stack(masks)[:, None]

    docs = sliding.sliding_documents(mask, window)
    assert docs is not None
    # Non-sliding holey/empty row must cleanly reject to None.
    bad = mask.clone()
    bad[0, 0, -1, :] = False
    assert sliding.sliding_documents(bad, window) is None

    out_fa = sliding._flash_varlen_sliding_attention(q, k, v, docs, scaling=1.0, window=window)
    dq_fa, dk_fa, dv_fa = torch.autograd.grad(out_fa, (q, k, v), dy)

    qf, kf, vf = q.float().detach().requires_grad_(), k.float().detach().requires_grad_(), v.float().detach().requires_grad_()
    kr = kf.repeat_interleave(heads // kv_heads, dim=1)
    vr = vf.repeat_interleave(heads // kv_heads, dim=1)
    out_ref = torch.nn.functional.scaled_dot_product_attention(qf, kr, vr, attn_mask=mask, scale=1.0).transpose(1, 2)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (qf, kf, vf), dy.float())

    for a, ref, tol in [
        (out_fa, out_ref, 5e-3),
        (dq_fa, dq_ref, 8e-3),
        (dk_fa, dk_ref, 8e-3),
        (dv_fa, dv_ref, 8e-3),
    ]:
        assert ((a.float() - ref.float()).norm() / (ref.float().norm() + 1e-12)).item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gemma4_fused_topk_softmax_scale_parity():
    g = torch.Generator(device="cuda").manual_seed(211)
    logits = (torch.randn((256, 128), device="cuda", generator=g) * 2.0).bfloat16().requires_grad_()
    scale = (1.0 + 0.1 * torch.randn((128,), device="cuda", generator=g)).bfloat16().requires_grad_()
    dy = torch.randn((256, 8), device="cuda", dtype=torch.float32, generator=g)

    l_ref = logits.detach().clone().requires_grad_()
    s_ref = scale.detach().clone().requires_grad_()
    probs = torch.nn.functional.softmax(l_ref, dim=-1, dtype=torch.float32)
    w_ref, idx_ref = torch.topk(probs, k=8, dim=-1)
    w_ref = (w_ref / w_ref.sum(dim=-1, keepdim=True)) * s_ref[idx_ref]
    w_ref.backward(dy)

    w_got, idx_got = _FusedTopKSoftmaxScale.apply(logits, scale, 8)
    w_got.backward(dy)

    assert torch.equal(idx_got, idx_ref)
    torch.testing.assert_close(w_got, w_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits.grad, l_ref.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(scale.grad, s_ref.grad, rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_causal_fused_fp32_score_masked_softmax_matches_mask():
    g = torch.Generator(device="cuda").manual_seed(223)
    b, kv_h, grp, seq, dim = 1, 2, 4, 256, 64
    q = (torch.randn((b * kv_h, grp * seq, dim), device="cuda", generator=g) * 0.2).bfloat16()
    k_t = (torch.randn((b * kv_h, dim, seq), device="cuda", generator=g) * 0.2).bfloat16()
    dp = torch.randn((b, kv_h, grp, seq, seq), device="cuda", dtype=torch.bfloat16, generator=g)
    mask = torch.ones((b, 1, 1, seq, seq), dtype=torch.bool, device="cuda").tril()

    q1, k1 = q.clone().requires_grad_(), k_t.clone().requires_grad_()
    p1 = fused_fp32_score_masked_softmax(
        q1, k1, None, batch=b, kv_heads=kv_h, group=grp, q_len=seq, kv_len=seq, causal=True, scale=0.5
    )
    p1.backward(dp)

    q2, k2 = q.clone().requires_grad_(), k_t.clone().requires_grad_()
    p2 = fused_fp32_score_masked_softmax(
        q2, k2, mask, batch=b, kv_heads=kv_h, group=grp, q_len=seq, kv_len=seq, causal=False, scale=0.5
    )
    p2.backward(dp)

    assert torch.equal(p1, p2)
    assert torch.equal(q1.grad, q2.grad)
    assert torch.equal(k1.grad, k2.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_triton_bf16_norm_sq_partitioned_and_ring_parity():
    g = torch.Generator(device="cuda").manual_seed(227)
    shards = [torch.randn((128, 64), device="cuda", dtype=torch.bfloat16, generator=g) for _ in range(32)]
    shards.reverse()
    shards += [torch.randn((256,), device="cuda", dtype=torch.float32, generator=g) for _ in range(3)]
    ref = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(shards, dtype=torch.float32))).pow(2)
    for _ in range(20):
        got = local_grad_norm_sq(shards, device=torch.device("cuda"))
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_varlen_causal_gqa_attention_matches_sdpa():
    g = torch.Generator(device="cuda").manual_seed(233)
    b, heads, kv_heads, seq, dim = 1, 16, 2, 512, 512
    q = (torch.randn((b, heads, seq, dim), device="cuda", generator=g) * 0.1).bfloat16().requires_grad_()
    k = (torch.randn((b, kv_heads, seq, dim), device="cuda", generator=g) * 0.1).bfloat16().requires_grad_()
    v = (torch.randn((b, kv_heads, seq, dim), device="cuda", generator=g) * 0.1).bfloat16().requires_grad_()
    dy = torch.randn((b, seq, heads, dim), device="cuda", dtype=torch.bfloat16, generator=g)
    cu = torch.tensor([0, 200, seq], dtype=torch.int32, device="cuda")

    out_gqa = sliding._varlen_causal_attention(q, k, v, (cu, seq - 200), scaling=0.25)
    dq_gqa, dk_gqa, dv_gqa = torch.autograd.grad(out_gqa, (q, k, v), dy)

    pos = torch.arange(seq, device="cuda")
    doc = (pos >= 200).to(torch.int32)
    mask = ((pos[None] <= pos[:, None]) & (doc[None] == doc[:, None]))[None, None]
    qf, kf, vf = q.float().detach().requires_grad_(), k.float().detach().requires_grad_(), v.float().detach().requires_grad_()
    kr = kf.repeat_interleave(heads // kv_heads, dim=1)
    vr = vf.repeat_interleave(heads // kv_heads, dim=1)
    out_ref = torch.nn.functional.scaled_dot_product_attention(qf, kr, vr, attn_mask=mask, scale=0.25).transpose(1, 2)
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (qf, kf, vf), dy.float())

    for got, ref, tol in [(out_gqa, out_ref, 5e-3), (dq_gqa, dq_ref, 1e-2), (dk_gqa, dk_ref, 1e-2), (dv_gqa, dv_ref, 1e-2)]:
        assert ((got.float() - ref.float()).norm() / (ref.float().norm() + 1e-12)).item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_moe_fused_tail_bit_exact_parity():
    g = torch.Generator(device="cuda").manual_seed(239)
    n_experts, n_tokens, top_k, width, hidden = 8, 96, 4, 256, 384
    n_sorted = n_tokens * top_k
    counts = torch.tensor([0, 64, 16, 0, 128, 32, 96, 48], device="cuda", dtype=torch.int32)
    assert int(counts.sum().item()) == n_sorted
    offs = counts.cumsum(0, dtype=torch.int32)
    perm = torch.randperm(n_sorted, device="cuda", generator=g, dtype=torch.int32)
    sorted_token_idx = (perm // top_k).to(torch.int64)
    inv_map = build_inv_map(sorted_token_idx, n_tokens, top_k)

    combine = GluCombine.gelu_tanh()
    gu0 = (torch.randn((n_sorted, 2 * width), device="cuda", generator=g) * 0.1).bfloat16()
    w0 = (torch.randn((n_experts, width, hidden), device="cuda", generator=g) * 0.05).bfloat16()
    rw0 = torch.softmax(torch.randn((n_tokens, top_k), device="cuda", generator=g), dim=-1).bfloat16().reshape(-1)
    dy = torch.randn((n_tokens, hidden), device="cuda", dtype=torch.bfloat16, generator=g)

    # Reference path: GluCombine.packed -> grouped_mm -> MoEWeightedUnpermute
    gu_r = gu0.clone().requires_grad_()
    w_r = w0.clone().requires_grad_()
    rw_r = rw0.clone().requires_grad_()
    out_r = MoEWeightedUnpermute.apply(grouped_mm(combine.packed(gu_r), w_r, offs=offs), rw_r, sorted_token_idx, inv_map)
    dgu_r, dw_r, drw_r = torch.autograd.grad(out_r, (gu_r, w_r, rw_r), dy)

    # Path A: fused_packed_glu_down -> MoEWeightedUnpermute
    gu_a = gu0.clone().requires_grad_()
    w_a = w0.clone().requires_grad_()
    rw_a = rw0.clone().requires_grad_()
    out_a = MoEWeightedUnpermute.apply(fused_packed_glu_down(gu_a, w_a, offs, combine), rw_a, sorted_token_idx, inv_map)
    dgu_a, dw_a, drw_a = torch.autograd.grad(out_a, (gu_a, w_a, rw_a), dy)

    # Path B: fused_packed_glu_down_unpermute
    gu_b = gu0.clone().requires_grad_()
    w_b = w0.clone().requires_grad_()
    rw_b = rw0.clone().requires_grad_()
    out_b = fused_packed_glu_down_unpermute(gu_b, w_b, rw_b, sorted_token_idx, inv_map, offs, combine)
    dgu_b, dw_b, drw_b = torch.autograd.grad(out_b, (gu_b, w_b, rw_b), dy)

    for got, ref in [(out_a, out_r), (dgu_a, dgu_r), (dw_a, dw_r), (drw_a, drw_r), (out_b, out_r), (dgu_b, dgu_r), (dw_b, dw_r), (drw_b, drw_r)]:
        assert torch.equal(got, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires Hopper")
@pytest.mark.parametrize("fp8_grad", [False, True])
def test_gemma_dense_graph_uses_live_unsharded_weights(fp8_grad):
    if torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper row-scaled FP8")
    torch.manual_seed(723)
    pool = DenseGraphPool()
    shape = (1, 1024, 704)
    for _iteration in range(3):
        inputs = []
        expected = []
        actual = []
        for _ in range(2):
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            w = torch.randn((256, 704), device="cuda", dtype=x.dtype, requires_grad=True)
            grad = torch.randn((1, 1024, 256), device="cuda", dtype=x.dtype)
            expected.append(_Projection.apply(x, w, True, fp8_grad, None))
            actual.append(_Projection.apply(x, w, True, fp8_grad, pool.for_shape(shape)))
            inputs.append((x, w, grad))
        # Backward in reverse order after another layer of the SAME geometry has reused the static slots.
        for i in (1, 0):
            x, w, grad = inputs[i]
            torch.testing.assert_close(actual[i], expected[i], atol=0, rtol=0)
            got = torch.autograd.grad(actual[i], (x, w), grad)
            want = torch.autograd.grad(expected[i], (x, w), grad)
            for g, e in zip(got, want, strict=True):
                torch.testing.assert_close(g, e, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.parametrize("length", [1024, 2048])
def test_shared_geglu_graph_preserves_each_layers_values_and_gradients(length):
    torch.manual_seed(521)
    pool = DenseGraphPool()
    shape = (1, length, 2816)
    combine = GluCombine.gelu_tanh()

    def sample(size):
        return torch.empty(size, device="cuda", dtype=torch.bfloat16).normal_(std=0.02).requires_grad_()

    for _step in range(2):
        calls = []
        for _layer in range(2):
            x = sample(shape)
            gate, up = sample((2112, 2816)), sample((2112, 2816))
            down = sample((2816, 2112))
            args = (x, gate, up, down)
            actual = _SharedGeGLU.apply(*args, pool.for_shape(shape))
            expected = combine(x @ gate.T, x @ up.T) @ down.T
            calls.append((actual, expected, args, torch.randn_like(actual)))
        for actual, expected, args, dy in reversed(calls):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            got = torch.autograd.grad(actual, args, dy)
            want = torch.autograd.grad(expected, args, dy)
            for a, b in zip(got, want, strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert pool.replays == 8


@gpu_test_main(exact_world_size=1)
def run(ctx):
    return {"checks": {"kernel_parity": pytest.main([__file__, "-q"]) == pytest.ExitCode.OK}}


if __name__ == "__main__":
    run()
