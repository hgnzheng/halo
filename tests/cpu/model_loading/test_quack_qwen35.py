"""Run the installed Quack Python forwards and backwards with CPU substitutes only for CUDA kernels."""

import importlib
import inspect
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import quack_qwen35 as adapters
from halo.model_loading.liger import dispatch
from halo.model_loading.liger import qwen3_5_flce as flce
from halo.models import gated_delta_recompute as norms


@pytest.fixture
def quack_norm(monkeypatch):
    module = importlib.import_module("quack.rmsnorm")
    fwd = inspect.signature(module.rmsnorm_fwd)
    bwd = inspect.signature(module.rmsnorm_bwd)

    def forward(x, weight, **kwargs):
        fwd.bind(x, weight, **kwargs)
        assert x.ndim == 2 and weight.ndim == 1
        assert kwargs["weight_offset"] == 1.0
        eps = kwargs["eps"]
        y = module.rmsnorm_ref(x, weight, eps=eps, weight_offset=kwargs["weight_offset"])
        return y, x, (x.float().square().mean(-1) + eps).rsqrt()

    def backward(x, weight, dout, rstd, *args, **kwargs):
        bwd.bind(x, weight, dout, rstd, *args, **kwargs)
        dx, dw = module.rmsnorm_bwd_ref(x, weight, dout, rstd, weight_offset=kwargs["weight_offset"])
        return dx, dw, None, None

    monkeypatch.setattr(module, "rmsnorm_fwd", forward)
    monkeypatch.setattr(module, "rmsnorm_bwd", backward)
    monkeypatch.setenv("HALO_OPT_HF_QUACK_RMS", "1")
    return module


@pytest.mark.parametrize("shape", [(2, 3, 2048), (2, 3, 2, 256)])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_wrapper_and_gradients(quack_norm, shape, weight_dtype):
    torch.manual_seed(91)
    x = torch.randn(shape, dtype=torch.bfloat16).transpose(0, 1).requires_grad_()
    w = (torch.randn(shape[-1] * 2) * 0.05).to(weight_dtype)[::2].requires_grad_()
    owner = SimpleNamespace(weight=w, variance_epsilon=0.001)
    with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
        y = norms.qwen35_rmsnorm_forward(owner, x)
    assert "RMSNormFunction" in str(y.grad_fn.next_functions[0][0])
    expected = norms.qwen35_native_rmsnorm_forward(owner, x)
    torch.testing.assert_close(y, expected, rtol=0.008, atol=1e-6)
    dy = torch.randn_like(y)
    actual_grads = torch.autograd.grad(y, (x, w), dy)
    expected_grads = torch.autograd.grad(expected, (x, w), dy)
    for actual, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0.008, atol=1e-5)


def test_rmsnorm_uses_bf16_rounded_residual(quack_norm):
    a = torch.ones(1, 3, 2048, dtype=torch.bfloat16)
    b = torch.full_like(a, 0.003)
    b[..., 1::2].neg_()
    weight = torch.zeros(a.shape[-1], dtype=torch.float32)
    with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
        assert not norms.can_join_qwen35_residual(a, b, weight)
        residual, normalized = norms.qwen35_residual_norm(a, b, weight, 1e-6)
    assert torch.equal(residual, a + b)
    assert torch.equal(normalized, quack_norm.rmsnorm_ref(a + b, weight, weight_offset=1.0))


@pytest.fixture
def quack_ce(monkeypatch):
    module = importlib.import_module("quack.linear_cross_entropy")
    calls = []
    signature = inspect.signature(module.cross_entropy_fwd_out)

    def ce(x, target, target_logit, *, loss, lse, dx, weight, ignore_index):
        signature.bind(x, target, target_logit, loss=loss, lse=lse, dx=dx, weight=weight, ignore_index=ignore_index)
        calls.append((x.shape, target.clone()))
        assert x.shape[0] % 8 == 0 and ignore_index == -100
        loss.copy_(F.cross_entropy(x.float(), target.long(), reduction="none"))
        if dx is not None:
            grad = x.float().softmax(-1)
            grad.scatter_add_(1, target.clamp_min(0).long()[:, None], -torch.ones_like(grad[:, :1]))
            dx.copy_(grad.masked_fill((target == -100)[:, None], 0.0))

    def gemm(a, b, out=None, *, out_dtype=None, alpha=1.0, tuned):
        assert not tuned
        value = (a.float() @ b.float()) * alpha
        return value.to(out_dtype) if out is None else out.copy_(value)

    def gemm_add(a, b, c, *, alpha=1.0, beta=1.0, tuned, out_dtype=None):
        assert not tuned
        value = (a.float() @ b.float()) * alpha + c * beta
        return c.copy_(value) if out_dtype is None else value.to(out_dtype)

    monkeypatch.setattr(module, "cross_entropy_fwd_out", ce)
    monkeypatch.setattr(module, "gemm", gemm)
    monkeypatch.setattr(module, "gemm_add", gemm_add)
    monkeypatch.setattr(module, "gemm_add_inplace", gemm_add)
    monkeypatch.setenv("HALO_OPT_HF_QUACK_CE", "1")
    return calls


@pytest.mark.parametrize("rows", [1, 8, 31, 1025, 2057])
@pytest.mark.parametrize("count", [None, 4031])
@pytest.mark.parametrize("accuracy", [True, False])
def test_installed_chunked_loss_and_gradients(quack_ce, rows, count, accuracy):
    torch.manual_seed(39)
    h = torch.randn(rows, 16, requires_grad=True)
    w = torch.randn(64, 16, requires_grad=True)
    logits = h @ w.T
    labels = logits.argmax(-1)
    labels[1::3] = -100
    labels[2::3] = (labels[2::3] + 1) % len(w)
    denominator = torch.tensor(count) if count else None
    loss, acc = flce._fused_loss(h, w, labels, labels, denominator, accuracy, False)
    reference = F.cross_entropy(logits, labels, reduction="sum") / (count or (labels != -100).sum())
    torch.testing.assert_close(loss, reference)
    grads = torch.autograd.grad(loss, (h, w))
    references = torch.autograd.grad(reference, (h, w))
    for actual, expected in zip(grads, references, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)
    if accuracy:
        torch.testing.assert_close(acc, (logits.argmax(-1) == labels).sum() / (labels != -100).sum())
    else:
        assert acc is None
    active = labels[labels != -100]
    assert torch.equal(torch.cat([y for _, y in quack_ce]), F.pad(active, (0, -len(active) % 8), value=-100))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("grad", [False, True])
def test_multiple_chunks_and_ties(quack_ce, dtype, grad):
    x = torch.ones(33, 16, dtype=dtype, requires_grad=grad)
    weight = torch.zeros(32, 16, dtype=dtype, requires_grad=grad)
    targets = torch.arange(33) % 2
    loss, acc = adapters.quack_loss(x, weight, targets, 33, True, 8)
    torch.testing.assert_close(loss, torch.tensor(32.0).log())
    torch.testing.assert_close(acc, torch.tensor(17 / 33))
    assert len(quack_ce) == 5
    if grad:
        loss.backward()
        assert torch.count_nonzero(x.grad) == 0
        reference = F.cross_entropy(x.float() @ weight.float().T, targets)
        torch.testing.assert_close(weight.grad, torch.autograd.grad(reference, weight)[0])


def test_implicit_shift_and_empty_labels(quack_ce):
    h = torch.randn(2, 4, 16, requires_grad=True)
    w = torch.randn(64, 16, requires_grad=True)
    labels = torch.arange(8).reshape(2, 4)
    loss, _ = flce._fused_loss(h, w, labels, None, None, True, False)
    torch.testing.assert_close(loss, F.cross_entropy((h[:, :-1] @ w.T).reshape(-1, 64), labels[:, 1:].reshape(-1)))
    labels.fill_(-100)
    empty, acc = flce._fused_loss(h, w, labels, None, 9, True, False)
    assert empty.item() == acc.item() == 0 and len(quack_ce) == 1
    empty.backward()
    assert torch.count_nonzero(w.grad) == torch.count_nonzero(h.grad) == 0


def test_unsafe_settings_and_targets_fail(quack_ce):
    x, w = torch.ones(2, 16), torch.ones(32, 16)
    targets = torch.tensor([1, 32])
    with pytest.raises(ValueError, match="token scaling"):
        flce._fused_loss(x, w, targets, targets, None, True, True)
    with pytest.raises(RuntimeError, match="outside vocabulary"):
        adapters.quack_loss(x, w, targets, 2, True, 8)
    with pytest.raises(ValueError, match="eight-aligned"):
        adapters.quack_loss(x, w[:-1], targets, 2, True, 8)
    with pytest.raises(TypeError, match="integer targets"):
        adapters.quack_loss(x, w, targets.float(), 2, True, 8)
    assert not quack_ce


def test_detect_unobservable_projection(monkeypatch, quack_ce):
    module = importlib.import_module("quack.linear_cross_entropy")
    monkeypatch.setattr(module, "chunked_linear_cross_entropy", lambda *a, **kw: torch.zeros(()))
    with pytest.raises(RuntimeError, match="projection changed"):
        adapters.quack_loss(torch.ones(1, 16), torch.ones(32, 16), torch.zeros(1, dtype=torch.long), 1, True, 8)


@pytest.mark.parametrize("rms, ce", [(True, False), (False, True), (True, True), (False, False)])
def test_reapplier_cannot_replace_requested_quack_paths(monkeypatch, rms, ce):
    config = SimpleNamespace(model_type="qwen3_5_moe", text_config=None)
    monkeypatch.setenv("HALO_OPT_HF_QUACK_RMS", str(int(rms)))
    monkeypatch.setenv("HALO_OPT_HF_QUACK_CE", str(int(ce)))
    applied = {"rms_norm": True, "fused_linear_cross_entropy": True}
    flags = dispatch.trl_reapplication_config(config, applied)
    assert flags["rms_norm"] is not rms
    assert flags["fused_linear_cross_entropy"] is not ce
    assert all(applied.values())


@pytest.mark.parametrize("flag, disabled", [("RMS", "rms_norm"), ("CE", "fused_linear_cross_entropy")])
def test_disabled_kernel_fails_during_load(monkeypatch, flag, disabled):
    config = SimpleNamespace(model_type="qwen3_5_moe", text_config=None)
    monkeypatch.setenv(f"HALO_OPT_HF_QUACK_{flag}", "1")
    monkeypatch.setattr(dispatch, "_run_resolved_applier", lambda *args: {disabled: False})
    monkeypatch.setattr(dispatch, "sanitize_liger_config", lambda config, **kwargs: config)
    monkeypatch.setattr(dispatch, "patch_qwen3_5_moe_multimodal_flce", lambda: True)
    with pytest.raises(ValueError, match="Quack"):
        dispatch.apply_liger_kernel(config, {disabled: False})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
