"""Loss, routing, rank budget and optimizer-step checks for GPT-OSS."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import GptOssConfig, GptOssForCausalLM
from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func

from halo.callbacks import gpt_oss_memory as memory
from halo.distributed.rank_uniform_env import rank_uniform_settings
from halo.kernels.gpt_oss_ce import CompletionCE
from halo.models.families.gpt_oss_sft import bind_loss, collate_targets, router_aux_loss
from halo.models.moe.router_aux_gradient import install_router_aux_gradient
from halo.runtime.device_caps import Memory
from halo.trainers.parallelism import grad_sync
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.repo import probe_findings


def _check_chunks():
    torch.manual_seed(120)
    for n, vocab in [(0, 64), (1, 512), (7, 8199), (3, 201088)]:
        x = torch.randn(n, 16, requires_grad=True)
        w = torch.randn(vocab, 16, requires_grad=True)
        with torch.no_grad():
            if n:
                w[-1].copy_(w[0])
                x[0].zero_()
            if vocab == 8199:
                x.round_()
                w.round_()
                x[1:, 0] = 65536
                w[:, 0] = 1
        y = torch.arange(n).long()
        if n > 1:
            y[-1] = vocab - 1
        actual, hits, entropy = CompletionCE.apply(x, w, y, 3)
        z = (x @ w.T).double()
        ref = F.cross_entropy(z, y, reduction="sum").float()
        torch.testing.assert_close(actual, ref)
        assert hits == (z.argmax(-1) == y).sum()
        torch.testing.assert_close(entropy, -(z.softmax(-1) * z.log_softmax(-1)).sum().float())
        for keep in (True, False):
            got = torch.autograd.grad(actual * 0.125, (x, w), retain_graph=keep)
            expected = torch.autograd.grad(ref * 0.125, (x, w), retain_graph=keep)
            torch.testing.assert_close(got, expected, atol=2e-6, rtol=1e-4)


def test_interpreted_loss():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.models.test_gpt_oss_training import _check_chunks
_check_chunks()
print("CE_ERRORS:")
"""
    assert probe_findings(script, "CE_ERRORS:") == []


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_aux_loss_and_gradients(masked, dtype):
    torch.manual_seed(306)
    inputs = tuple(torch.randint(-2, 3, (17, 32)).to(dtype).requires_grad_() for _ in range(24))
    mask = torch.arange(17).unsqueeze(0).ne(4) if masked else None
    ref = load_balancing_loss_func(inputs, 32, 4, mask)
    result = router_aux_loss(inputs, 32, 4, mask)
    torch.testing.assert_close(result, ref)
    torch.testing.assert_close(torch.autograd.grad(result, inputs), torch.autograd.grad(ref, inputs))


def test_retention_order_and_pressure(monkeypatch):
    config = SimpleNamespace(
        layer_types=["sliding_attention", "full_attention"] * 12, _attn_implementation="flash_attention_2"
    )
    assert memory.retention_order(config, 24) == list(range(23, 0, -2)) + list(range(22, -1, -2))
    config._attn_implementation = "eager"
    assert memory.retention_order(config, 24) == list(range(23, -1, -1))
    config._attn_implementation = "flash_attention_2"
    model = SimpleNamespace(config=config, parameters=lambda: ())
    layers = [SimpleNamespace(_gradient_checkpointing_func=SimpleNamespace(_ep_scoped=True)) for _ in range(24)]
    monkeypatch.setattr(memory, "plan_layers", lambda model: layers)
    monkeypatch.setattr(memory, "memory_snapshot", lambda: Memory(80 << 30, 80 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 20 << 30)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 72 << 30)
    callback = memory.GptOssMemory(16384)
    callback.on_train_begin(None, None, None, model)
    assert callback.retained == 13
    assert all(not layer.gradient_checkpointing for layer in layers[1::2])
    callback.steps = 2
    callback.on_step_end(None, None, None, model)
    assert not callback.retained and all(layer.gradient_checkpointing for layer in layers)


def test_retention_pressure_and_skew():
    gib = 1 << 30
    keep = memory.retained_layers
    assert all(keep(n, 24, 75 * gib, 15 * gib) == 24 for n in (1024, 2048, 4096, 8192))
    assert keep(8192, 24, 38 * gib, 15 * gib) < 24
    assert keep(8192, 24, 75 * gib, 15 * gib, peak=74 * gib, previous=24) < 24
    assert 0 <= keep(32768, 24, 75 * gib, 15 * gib) < keep(16384, 24, 75 * gib, 15 * gib) < 24
    assert keep(32768, 24, 40 * gib, 15 * gib) == 0


@pytest.mark.parametrize("checkpointed", [0, 1, 2])
def test_budgeted_model_keeps_router_gradient(monkeypatch, checkpointed):
    torch.manual_seed(404)
    cfg = dict(TINY_GPTOSS_CONFIG, output_router_logits=True, router_aux_loss_coef=0.1, num_hidden_layers=2)
    model = GptOssForCausalLM(GptOssConfig(**cfg)).train()
    assert install_router_aux_gradient(model)
    ids = torch.randint(0, 1024, (2, 12))
    labels = ids.clone()
    labels[:, :5] = -100
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "labels": labels,
        "use_cache": False,
        "num_items_in_batch": 47,
        "output_router_logits": True,
    }
    reference = model(**inputs)
    reference.loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()
    bind_loss(model)
    monkeypatch.setattr(memory, "memory_snapshot", lambda: Memory(79 << 30, 70 << 30, 5 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 5 << 30)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 5 << 30)
    monkeypatch.setattr(memory, "rank_min", lambda limits: [min(limits[0], 2 - checkpointed)])
    memory.GptOssMemory(24).on_train_begin(None, None, None, model)
    assert sum(layer.gradient_checkpointing for layer in model.model.layers) == checkpointed
    out = model(**collate_targets(lambda x: x, inputs))
    assert out.logits is None and out._halo_token_metrics[-1] == 14
    torch.testing.assert_close(out.loss, reference.loss)
    torch.testing.assert_close(out.aux_loss, reference.aux_loss)
    out.loss.backward()
    torch.testing.assert_close({n: p.grad for n, p in model.named_parameters() if p.grad is not None}, grads)


@pytest.mark.parametrize("moe,dispatch", [(False, False), (False, True), (True, False), (True, True)])
def test_precision_arm(monkeypatch, moe, dispatch):
    monkeypatch.delenv("HALO_GPT_OSS_FP8", raising=False)
    knobs = {"HALO_OPT_GPTOSS_FP8_MOE": moe, "HALO_OPT_GPTOSS_FP8_DISPATCH": dispatch}
    for name, enabled in knobs.items():
        monkeypatch.delenv(name, raising=False)
        if enabled:
            monkeypatch.setenv(name, "1")
    settings = rank_uniform_settings()
    assert knobs.items() <= settings.items()


def test_ep8_bucket_once(monkeypatch):
    params = [torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)) for _ in range(4)]
    for p in params:
        p.grad = torch.arange(4, dtype=p.dtype)
    params[-1].grad = None
    ep = SimpleNamespace(
        runs_post_backward_sweep=True, dp_scope_group=None, stage_world_size=8, fp32_grad_reduce=False
    )
    trainer = SimpleNamespace(
        _ep_config=ep,
        state=SimpleNamespace(global_step=1),
        _ep_router_bucket=[params[0]],
        _top_level_model=lambda: SimpleNamespace(parameters=lambda: iter(params)),
        _get_sharded_expert_param_ids=lambda: {id(p) for p in params[1:]},
    )
    monkeypatch.setattr(grad_sync, "agree_grad_presence", lambda ps, g: ps)
    calls = []
    monkeypatch.setattr(grad_sync, "reduce_grads_bucketed", lambda grads, **kw: calls.append((grads, kw)))
    grad_sync.GradientSyncMixin._run_deferred_grad_sweep(trainer)
    assert len(calls) == 1 and calls[0][1]["divisor"] == 8 and calls[0][0] == [params[0].grad]
    for p in params[1:3]:
        torch.testing.assert_close(p.grad, params[0].grad / 8)
    assert params[-1].grad is None
    with pytest.raises(RuntimeError, match="twice"):
        grad_sync.GradientSyncMixin._run_deferred_grad_sweep(trainer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
