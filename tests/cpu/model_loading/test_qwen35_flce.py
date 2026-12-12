"""CPU contracts. Torch substitutes only the CUDA loss backend in helper tests.

Real model tests exercise the CPU fallback, NOT the Triton fused implementation.
GPU loss/gradient parity remains a separate required gate.
"""

import copy
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from transformers import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

from halo.distributed.fsdp import configure_fused_output_head
from halo.model_loading.liger import qwen3_5_flce as flce
from tests.common.models import TINY_QWEN35_MOE_CONFIG, TINY_QWEN35_VISION_CONFIG


@pytest.fixture
def patched_owner(monkeypatch):
    owner = Qwen3_5MoeForConditionalGeneration
    original = getattr(owner, "_halo_qwen35_orig_forward", owner.forward)
    monkeypatch.setattr(owner, "forward", original)
    monkeypatch.setattr(owner, "_halo_qwen35_flce_patched", False, raising=False)
    monkeypatch.setattr(owner, "_halo_qwen35_orig_forward", original, raising=False)
    flce.patch_qwen3_5_moe_multimodal_flce()
    return original


@pytest.fixture
def torch_backend(monkeypatch):
    calls = []

    def backend(hidden, weight, targets, **kwargs):
        calls.append((hidden.shape, weight, kwargs))
        assert kwargs["accum_dtype"] == torch.float32
        logits = F.linear(hidden, weight).float()
        count = kwargs["num_items_in_batch"]
        loss = F.cross_entropy(logits, targets, reduction="mean" if count is None else "sum")
        if count is not None:
            loss = loss / count
        acc = (logits.argmax(-1) == targets).float().mean() if kwargs["return_token_accuracy"] else None
        return loss, None, acc, None

    monkeypatch.setattr(flce, "fixed_fused_linear_cross_entropy", backend)
    return calls


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("count", [None, 19])
@pytest.mark.parametrize("mask", ["none", "partial", "all"])
@pytest.mark.parametrize("explicit_shift", [False, True])
def test_helper_loss_and_both_gradients(torch_backend, dtype, count, mask, explicit_shift):
    torch.manual_seed(12)
    hidden = torch.randn(2, 7, 16, dtype=dtype, requires_grad=True)
    weight = torch.randn(2048, 16, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, 2048, (2, 7))
    if mask == "partial":
        labels[:, 2:5] = -100
    elif mask == "all":
        labels.fill_(-100)
    targets = labels if explicit_shift else F.pad(labels, (0, 1), value=-100)[:, 1:]
    denominator = None if count is None else torch.tensor(count)
    loss, _ = flce._fused_loss(hidden, weight, labels, targets if explicit_shift else None, denominator, True, False)
    reference = F.cross_entropy(
        F.linear(hidden, weight).float().reshape(-1, 2048),
        targets.reshape(-1),
        reduction="mean" if count is None else "sum",
    )
    if count is not None:
        reference = reference / count
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(loss, reference, atol=tol, rtol=tol, equal_nan=True)
    actual_grads = torch.autograd.grad(loss, (hidden, weight), retain_graph=True)
    expected_grads = torch.autograd.grad(reference, (hidden, weight))
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    if torch_backend:
        assert torch_backend[0][1] is weight


def test_mixed_master_preserved(torch_backend):
    hidden = torch.randn(5, 16, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(2048, 16, requires_grad=True)
    labels = torch.arange(5)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, _ = flce._fused_loss(hidden, weight, labels, labels, 5, True, False)
    loss.backward()
    assert weight.dtype == weight.grad.dtype == torch.float32
    assert torch_backend[0][1] is weight


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("count", [None, 17])
@pytest.mark.parametrize("mask", ["none", "partial", "all"])
@pytest.mark.parametrize("tied", [False, True])
def test_real_model_cpu_fallback_gradients(patched_owner, dtype, count, mask, tied):
    torch.manual_seed(31)
    text = {
        **TINY_QWEN35_MOE_CONFIG,
        "vocab_size": 2048,
        "num_hidden_layers": 1,
        "layer_types": ["full_attention"],
        "tie_word_embeddings": tied,
        "router_aux_loss_coef": 0.001,
        "output_router_logits": True,
    }
    config = Qwen3_5MoeConfig(text_config=text, vision_config=TINY_QWEN35_VISION_CONFIG, tie_word_embeddings=tied)
    config._attn_implementation = "eager"
    model = Qwen3_5MoeForConditionalGeneration(config).to(dtype).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    reference = copy.deepcopy(model)
    ids = torch.randint(0, 2048, (1, 8))
    labels = ids.clone()
    if mask == "partial":
        labels[:, 2:5] = -100
    elif mask == "all":
        labels.fill_(-100)
    kwargs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "num_items_in_batch": count,
        "use_cache": False,
        "return_dict": True,
    }
    actual = model(**kwargs)
    expected = patched_owner(reference, **kwargs)
    assert actual.logits is not None  # CPU must execute the native fallback.
    tol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(actual.loss, expected.loss, atol=tol, rtol=tol, equal_nan=True)
    torch.testing.assert_close(actual.aux_loss, expected.aux_loss, atol=tol, rtol=tol)
    actual.loss.backward()
    expected.loss.backward()
    for (name, p), (other_name, q) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
        assert name == other_name
        assert (p.grad is None) == (q.grad is None), name
        if p.grad is not None:
            torch.testing.assert_close(p.grad, q.grad, atol=tol, rtol=tol, msg=name)
    if tied:
        assert model.lm_head.weight is model.get_input_embeddings().weight
    model.eval()
    reference.eval()
    with torch.no_grad():
        full = model(input_ids=ids, return_dict=True)
        sliced = model(input_ids=ids, logits_to_keep=1, return_dict=False)
        ref_sliced = patched_owner(reference, input_ids=ids, logits_to_keep=1, return_dict=False)
    assert full.logits.shape == (1, 8, 2048)
    assert len(sliced) == len(ref_sliced)
    assert any(torch.is_tensor(t) and t.shape == (1, 1, 2048) for t in sliced)


def test_pending_rows_late_or_stale_count_never_indexes_the_loss(torch_backend):
    labels = torch.tensor([[0, 2, -100], [7, -100, 5]])
    targets = F.pad(labels, (0, 1), value=-100)[:, 1:].reshape(-1)
    count = Mock()
    event = Mock()
    event.query.return_value = False
    rows = flce._PendingRows(torch.tensor([0, 4, 0, 0, 0, 0]), count, event, labels._version, targets)
    assert rows.resolve(labels, labels.device) is None  # int(count) would fail before the event.
    event.query.return_value = True
    rows = rows._replace(count=torch.tensor(2))
    valid = rows.resolve(labels, labels.device)
    assert torch.equal(valid, torch.tensor([0, 4]))
    x = torch.randn(2, 3, 8, requires_grad=True)
    w = torch.randn(16, 8, requires_grad=True)
    got, _ = flce._fused_loss(x, w, labels, rows.targets, rows.count, True, False, valid)
    assert torch_backend[0][0] == (2, 8)
    reference = F.cross_entropy(F.linear(x, w).flatten(0, 1), targets)
    torch.testing.assert_close(got, reference)
    torch.testing.assert_close(torch.autograd.grad(got, (x, w)), torch.autograd.grad(reference, (x, w)))
    labels[0, 1] = -100
    assert rows.resolve(labels, labels.device) is None


def test_head_guards():
    head = torch.nn.Linear(16, 2048, bias=False)
    assert flce._plain_head(head)
    handle = head.register_forward_hook(lambda *args: None)
    assert not flce._plain_head(head)
    handle.remove()
    assert flce._plain_head(head)
    assert not flce._plain_head(torch.nn.Linear(16, 2048))


def test_chunk_bounds():
    for rows in range(1, 16385):
        budget = flce._chunk_mem_const(rows, 2048, 248320)
        factor = (248320 + budget * 2048 - 1) // (budget * 2048)
        count = (rows + factor - 1) // factor
        chunk = min(rows, 1 << (count - 1).bit_length())
        assert chunk <= 1024
        assert chunk * 248320 < 2**31 - 1


def test_idempotent(patched_owner):
    before = Qwen3_5MoeForConditionalGeneration.forward
    assert flce.patch_qwen3_5_moe_multimodal_flce()
    assert Qwen3_5MoeForConditionalGeneration.forward is before


@pytest.mark.parametrize("reshard", [False, True])
@pytest.mark.parametrize("mask", ["partial", "all"])
@pytest.mark.parametrize("fp32_head", [False, True])
def test_fsdp_head_runs_fused_loss_and_reduces_gradients(
    patched_owner, torch_backend, tmp_path, reshard, mask, fp32_head
):
    # Only CUDA eligibility and the Triton backend are substituted; FSDP is real CPU/gloo.
    dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{tmp_path / 'pg'}")
    try:
        mesh = init_device_mesh("cpu", (1,))
        config = Qwen3_5MoeConfig(
            text_config={
                **TINY_QWEN35_MOE_CONFIG,
                "vocab_size": 2048,
                "num_hidden_layers": 1,
                "layer_types": ["full_attention"],
                "tie_word_embeddings": False,
            },
            vision_config=TINY_QWEN35_VISION_CONFIG,
            tie_word_embeddings=False,
        )
        config._attn_implementation = "eager"
        model = Qwen3_5MoeForConditionalGeneration(config).train()
        if fp32_head:
            model.to(torch.bfloat16)
        reference = copy.deepcopy(model)
        if fp32_head:
            model.lm_head.float()
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16) if fp32_head else MixedPrecisionPolicy()
        fully_shard(model.lm_head, mesh=mesh, reshard_after_forward=reshard, mp_policy=policy)

        configure_fused_output_head(model.lm_head)
        fully_shard(model, mesh=mesh, reshard_after_forward=reshard)
        assert isinstance(model.lm_head, FSDPModule)
        assert isinstance(model.lm_head.weight, DTensor)
        assert flce._plain_head(model.lm_head)
        handle = model.lm_head.register_forward_hook(lambda *args: None)
        assert not flce._plain_head(model.lm_head)
        handle.remove()
        ids = torch.arange(8).unsqueeze(0)
        labels = ids.clone()
        labels[:, 2:5] = -100
        if mask == "all":
            labels.fill_(-100)
        for _ in range(2):
            with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
                actual = model(input_ids=ids, labels=labels, num_items_in_batch=8, use_cache=False)
            expected = patched_owner(reference, input_ids=ids, labels=labels, num_items_in_batch=8, use_cache=False)
            assert actual.logits is None  # original() always materializes logits.
            tol = 1e-2 if fp32_head else 1e-5
            torch.testing.assert_close(actual.loss, expected.loss, atol=tol, rtol=tol)
            actual.loss.backward()
            expected.loss.backward()
            assert isinstance(model.lm_head.weight, DTensor)
            torch.testing.assert_close(
                model.lm_head.weight.grad.to_local().float(), reference.lm_head.weight.grad.float(), atol=tol, rtol=tol
            )
            model.zero_grad()
            reference.zero_grad()
        if mask == "partial":
            assert len(torch_backend) == 2
            assert all(not isinstance(call[1], DTensor) for call in torch_backend)
        else:
            assert not torch_backend  # No valid targets; the zero loss must still reach FSDP backward.
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
