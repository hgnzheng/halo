"""Compare the frozen Mini BF16 head with the unchunked Transformers loss and hidden gradient."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopCausalLMOutputWithPast,
    Inkling2LoopForConditionalGeneration,
)

from halo.kernels import inkling_mini
from halo.kernels.inkling_chunked_head import HeadTileReplay, LabelRows, chunked_head, fixed_tiles
from halo.kernels.inkling_retention import uses_chunked_loss
from halo.models.families.inkling2_loss import with_mini_loss
from tests.common.inkling2 import tiny_inkling2_loop_config


@pytest.mark.parametrize("shifted,count", [(False, None), (True, torch.tensor(913))])
def test_mini_loss_only_matches_transformers(monkeypatch, shifted, count):
    torch.manual_seed(537)
    options = inkling_mini.MiniKernelOptions(portable_sft=True)
    assert options.w8_chunked_head and options.w13_head_graph and not options.fp8_moe
    monkeypatch.setattr(inkling_mini, "options", options)
    config = tiny_inkling2_loop_config()
    model = Inkling2LoopForConditionalGeneration(config).bfloat16().requires_grad_(False).train()
    hidden = torch.randn(2, 379, config.text_config.hidden_size, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(config.text_config.unpadded_vocab_size, hidden.shape[:2])
    labels[:, ::3] = -100
    calls = []

    def decoder(**kwargs):
        calls.append(uses_chunked_loss())
        return SimpleNamespace(
            last_hidden_state=hidden,
            cache=None,
            hidden_states=None,
            attentions=None,
            image_outputs=None,
            video_outputs=None,
            router_logits=None,
        )

    monkeypatch.setattr(model.model, "forward", decoder)
    kwargs = {"labels": labels, "use_cache": False}
    if shifted:
        kwargs.update(shift_labels=labels.roll(1, dims=1), num_items_in_batch=count)
    reference = model(**kwargs)
    optimized = with_mini_loss(type(model).forward, Inkling2LoopCausalLMOutputWithPast)
    result = optimized(model, _halo_inkling_loss_only=True, **kwargs)
    assert calls == [False, True] and not uses_chunked_loss()
    assert result.logits is None and reference.logits is not None
    assert torch.equal(result.loss, reference.loss)
    assert torch.equal(torch.autograd.grad(result.loss, hidden)[0], torch.autograd.grad(reference.loss, hidden)[0])


@pytest.mark.parametrize("chunk", [47, 128, 512])
@pytest.mark.parametrize("empty,count", [(False, None), (False, 1123), (True, None), (True, 0)])
def test_masked_bf16_tiles_keep_dense_reduction_order(chunk, empty, count):
    torch.manual_seed(25)
    x = torch.randn(2, 740, 128, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(512, 128, dtype=x.dtype)
    targets = torch.randint(500, x.shape[:2])
    targets[:, :: 1 if empty else 3] = -100
    logits = torch.tanh(F.linear(x, weight)[..., :500].float() / 30) * 30
    ref = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="mean" if count is None else "sum")
    if count is not None:
        ref = ref / count
    loss, _, _ = chunked_head(x, weight, targets, 500, 30, count, chunk, rows=LabelRows(targets))
    gradient, stats = fixed_tiles(x.flatten(0, 1), weight, targets.flatten(), 500, 30, count, chunk)
    for actual in (loss, stats[0]):
        torch.testing.assert_close(actual, ref, atol=0, rtol=0, equal_nan=True)
    for scale in (1, 1.25):
        expected = torch.autograd.grad(ref * scale, x, retain_graph=True)[0]
        assert torch.equal(torch.autograd.grad(loss * scale, x, retain_graph=True)[0], expected)
        if scale == 1:
            assert torch.equal(gradient.view_as(x), expected)


def test_bf16_full_mini_vocabulary():
    torch.manual_seed(415)
    vocab = 200058
    x = torch.randn(2, 13, 128, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, 128, dtype=x.dtype)
    targets = torch.randint(vocab, x.shape[:2])
    targets[:, ::3] = -100
    targets[0, -1] = vocab - 1
    ref = F.cross_entropy((F.linear(x, weight).float() / 30).tanh().flatten(0, 1) * 30, targets.flatten())
    with patch.object(F, "log_softmax", wraps=F.log_softmax) as softmax:
        loss, _, _ = chunked_head(x, weight, targets, vocab, 30, chunk=5, rows=LabelRows(targets))
    assert [len(call.args[0]) for call in softmax.call_args_list] == [5, 5, 5, 5, 5, 1]
    assert torch.equal(loss, ref)
    assert torch.equal(torch.autograd.grad(loss, x)[0], torch.autograd.grad(ref, x)[0])


@torch.no_grad()
def test_replay_scatter_restores_row_order_and_ignores_stale_tail():
    replay = HeadTileReplay()
    replay.x = torch.zeros(3, 8)
    replay.y = torch.full((3,), -100)
    replay.divisor = torch.empty(())
    replay.dx = torch.empty_like(replay.x)
    replay.metrics = torch.empty(3, 3)

    def update():
        replay.dx.copy_(replay.x / replay.divisor)
        replay.metrics.copy_(replay.x[:, :3])

    replay.graph = SimpleNamespace(replay=update)
    x = torch.arange(56, dtype=torch.float32).reshape(7, 8)
    keep = torch.tensor([1, 2, 4, 6])
    stats, dx = torch.zeros(7, 3), torch.zeros_like(x)
    for index in keep.split(3):
        replay._scatter(x, index + 1, torch.tensor(4.0), index, dx, stats)
    assert torch.equal(replay.y, torch.tensor([7, -100, -100]))
    expected = torch.zeros_like(x)
    expected[keep] = x[keep]
    assert torch.equal(stats, expected[:, :3])
    assert torch.equal(dx, expected / 4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
