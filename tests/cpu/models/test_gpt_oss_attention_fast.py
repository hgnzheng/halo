"""GPT-OSS packed projection, rotary gradients and shared attention replay."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gpt_oss.modeling_gpt_oss import apply_rotary_pos_emb

from halo.kernels import gpt_oss_attention_graph as graph
from halo.kernels.gpt_oss_attention import QKV_WIDTHS, ProjectQKV, RotaryQKV
from halo.models.attention import gpt_oss_fast as fast
from halo.models.gradient_checkpointing import RecomputeScope
from tests.common.repo import probe_findings


def test_rotary_and_attention_gradients():
    script = """
import os
os.environ['TRITON_INTERPRET'] = '1'
from tests.cpu.models.test_gpt_oss_attention_fast import _check_gradients
_check_gradients()
print("ROTARY_ERRORS:")
"""
    assert probe_findings(script, "ROTARY_ERRORS:") == []


def _check_gradients():
    torch.manual_seed(801)
    x = torch.randn(1, 5, 5120, dtype=torch.bfloat16, requires_grad=True)
    c, s = torch.randn(2, 1, 5, 32, dtype=x.dtype)
    q, k, v = (h.view(1, 5, -1, 64) for h in x.split(QKV_WIDTHS, -1))
    expected = (*apply_rotary_pos_emb(q, k, c, s, unsqueeze_dim=2), v)
    packed = RotaryQKV.apply(x, c, s)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)
    grads = tuple(torch.randn_like(t) for t in packed)
    torch.testing.assert_close(
        torch.autograd.grad(packed, x, grads), torch.autograd.grad(expected, x, grads), rtol=0, atol=0
    )

    for table_batch in (1, 2):
        x = torch.randn(2, 3, 5120, requires_grad=True)
        c, s = torch.randn(2, table_batch, 3, 32)
        q, k, v = (h.view(2, 3, -1, 64) for h in x.split(QKV_WIDTHS, -1))
        a, b = apply_rotary_pos_emb(q, k, c, s, unsqueeze_dim=2)
        out = RotaryQKV.apply(x, c, s)
        torch.testing.assert_close(out, (a, b, v))
        grads = tuple(torch.randn_like(z.transpose(0, 1)).contiguous().transpose(0, 1) for z in out)
        torch.testing.assert_close(torch.autograd.grad(out, x, grads), torch.autograd.grad((a, b, v), x, grads))

    def attend(module, q, k, v, mask, *, scaling, sliding_window, s_aux, dropout, **kwargs):
        assert sliding_window == module.sliding_window and dropout == 0.0
        assert s_aux is module.sinks and kwargs["position_ids"] is pos
        scores = (q @ k.repeat_interleave(8, dim=1).transpose(-1, -2)) * scaling + mask
        logits = torch.cat((scores, s_aux[None, :, None, None].expand(2, 64, 3, 1)), -1)
        probs = logits.softmax(-1)[..., :-1]
        out = probs @ v.repeat_interleave(8, dim=1)
        return out.transpose(1, 2), probs

    for window in (128, None):
        mod = SimpleNamespace(sliding_window=window, scaling=0.125, sinks=torch.randn(64, requires_grad=True))
        mask = torch.zeros(3, 3).masked_fill(torch.ones(3, 3).triu(1).bool(), -torch.inf)
        pos = torch.arange(3).expand(2, 3)
        x = torch.randn(2, 3, 5, requires_grad=True)
        ws = tuple(torch.randn(w, 5, requires_grad=True) for w in QKV_WIDTHS)
        bs = tuple(torch.randn(w, requires_grad=True) for w in QKV_WIDTHS)
        ow = torch.randn(7, 4096, requires_grad=True)
        ob = torch.randn(7, requires_grad=True)
        actual, probs = fast._attention(
            mod, attend, ProjectQKV.apply(x, *ws, *bs), ow, ob, c, s, mask, {"position_ids": pos}
        )
        q, k, v = (F.linear(x, w, b).view(2, 3, -1, 64).transpose(1, 2) for w, b in zip(ws, bs, strict=True))
        q, k = apply_rotary_pos_emb(q, k, c, s)
        out, ref_probs = attend(
            mod,
            q,
            k,
            v,
            mask,
            scaling=mod.scaling,
            sliding_window=window,
            s_aux=mod.sinks,
            dropout=0.0,
            position_ids=pos,
        )
        expected = F.linear(out.reshape(2, 3, 4096), ow, ob)
        torch.testing.assert_close(probs, ref_probs)
        torch.testing.assert_close(actual, expected)
        inputs = (x, *ws, *bs, ow, ob, mod.sinks)
        dy = torch.randn_like(expected)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy), rtol=2e-4, atol=2e-4
        )


@pytest.mark.parametrize("window", [128, None])
def test_graph_requires_explicit_no_padding_metadata(window):
    module = SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        sinks=None,
        sliding_window=window,
        scaling=0.125,
        is_causal=True,
    )
    x = torch.zeros(1, 1024, 4, requires_grad=True)
    offsets = torch.tensor([0, 1024], dtype=torch.int32)
    kw = {
        "cu_seq_lens_q": offsets,
        "cu_seq_lens_k": offsets,
        "max_length_q": 1024,
        "max_length_k": 1024,
        "deterministic": False,
    }

    def policy(inp=x, mask=None, **overrides):
        return fast._graph_policy(module, inp, mask, fast.flash_attention_forward, {**kw, **overrides})

    assert policy() == (window, 0.125, False)
    assert policy(mask=torch.ones(1, 1024)) is None
    assert policy(inp=x.expand(2, 1024, 4)) is None
    assert policy(cu_seq_lens_q=torch.tensor([0, 10, 1024], dtype=torch.int32)) is None
    assert policy(max_length_k=torch.tensor(1024)) is None
    assert policy(is_causal=False) is None
    assert policy(softcap=1.0) is None
    with RecomputeScope():
        assert policy() is None
    module.sinks = torch.zeros(64)
    assert policy() is None


def test_static_aliases_are_snapshotted_once():
    inputs = (torch.randn(2, 3), torch.randn(4))
    state = graph._Saved(inputs)
    for tensor in inputs:
        state.pack(tensor.reshape(-1))
    assert not state.buffers
    saved = torch.randn(4, 5)
    state.pack(saved)
    state.pack(saved.reshape(2, 10))
    assert len(state.buffers) == 1


def test_replay_restores_each_layer_state(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: None)
    pair = graph._Pair.__new__(graph._Pair)
    pair.stream = None
    operands = tuple(torch.randn(4, requires_grad=True, dtype=torch.bfloat16) for _ in range(9))
    metadata = (torch.randn(4), torch.randn(4), torch.tensor([0, 4]), torch.tensor([0, 4]))
    pair.inputs = tuple(torch.empty_like(x) for x in (*operands, *metadata))
    pair.saved = (torch.empty_like(operands[0]),)
    pair.dy = torch.empty_like(operands[0])
    pair.output = torch.empty_like(operands[0])
    pair.gradients = tuple(torch.empty_like(x) for x in operands)

    def forward():
        pair.saved[0].copy_(sum(pair.inputs[:9]))
        pair.output.copy_(pair.saved[0].square())

    def backward():
        for gradient in pair.gradients:
            gradient.copy_(2 * pair.saved[0] * pair.dy)

    pair.forward_graph = SimpleNamespace(replay=forward)
    pair.backward_graph = SimpleNamespace(replay=backward)
    second = tuple(torch.randn_like(x, requires_grad=True) for x in operands)
    a, b = (graph._Replay.apply(pair, *args, *metadata) for args in (operands, second))
    torch.testing.assert_close(a, sum(operands).square())
    torch.testing.assert_close(b, sum(second).square())
    for result, args in ((a, operands), (b, second), (a, operands)):
        dy = torch.randn_like(a)
        grads = torch.autograd.grad(result, args, dy, retain_graph=True)
        torch.testing.assert_close(grads, (2 * sum(args) * dy,) * 9)


def test_eager_non_graph_batch_falls_back_to_native_attention(monkeypatch):
    calls = []

    def native_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        calls.append((hidden_states.shape, attention_mask, kwargs))
        return "native", None

    monkeypatch.setattr(fast.modeling_gpt_oss.GptOssAttention, "forward", native_forward)
    monkeypatch.setattr(fast, "_can_pack", lambda *args: True)
    monkeypatch.setattr(fast, "_graph_policy", lambda *args: None)
    proj = SimpleNamespace(weight=None, bias=None)
    module = SimpleNamespace(
        q_proj=proj,
        k_proj=proj,
        v_proj=proj,
        o_proj=proj,
        config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        _halo_attention_graphs=SimpleNamespace(run=lambda *args: (_ for _ in ()).throw(AssertionError("graph ran"))),
    )
    x = torch.zeros(8, 1024, 4)
    pos = (torch.zeros(1, 1024, 32), torch.zeros(1, 1024, 32))
    out, weights = fast._forward(module, x, pos, None, extra=1)
    assert (out, weights) == ("native", None)
    assert calls == [((8, 1024, 4), None, {"extra": 1})]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
