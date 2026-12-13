"""Exercise the two Gemma stream joins with CPU tensors and ordered launch traces."""

import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from halo.distributed.expert_parallel.moe_layer import backward_overlap as block
from halo.kernels.fused_glu import GluCombine, gelu_tanh_mul_eager
from halo.kernels.lowp import gemma4_dense as dense
from halo.model_loading.liger import gemma4_decoder as decoder


@pytest.fixture
def streams(monkeypatch):
    trace = []
    parent = SimpleNamespace(wait_stream=lambda other: trace.append("join"))
    side = SimpleNamespace(wait_stream=lambda other: trace.append("fork"))

    @contextmanager
    def activate(stream):
        assert stream is side
        trace.append("enter")
        yield
        trace.append("exit")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", activate)
    monkeypatch.setattr(dense, "_dense_stream", lambda device: side)
    monkeypatch.setattr(block, "_weight_stream", lambda device: side)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda x, stream: trace.append("side" if stream is side else "main")
    )
    return trace


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(8, 4, bias=False)
        self.up_proj = nn.Linear(8, 4, bias=False)
        self.down_proj = nn.Linear(4, 8, bias=False)
        self._halo_glu_mul = GluCombine.gelu_tanh()

    def forward(self, x):
        return self.down_proj(self._halo_glu_mul(self.gate_proj(x), self.up_proj(x)))


@pytest.mark.parametrize("fail", [False, True])
def test_dense_fork_joins_after_experts_even_on_error(streams, monkeypatch, fail):
    mlp = _MLP().bfloat16()
    x = torch.randn((1, 3, 8), dtype=torch.bfloat16)
    gold = mlp(x) + x + x
    norm = SimpleNamespace(weight=None)

    def experts(values, ids, weights):
        streams.append("experts")
        if fail:
            raise RuntimeError("transport failure")
        return values

    def residual(a, b, skip, *args):
        streams.append("residual")
        return a + b + skip

    experts._gemma_activation_budget = (1, 2)
    layer = SimpleNamespace(
        mlp=mlp,
        experts=experts,
        enable_moe_block=True,
        hidden_size_per_layer_input=0,
        config=SimpleNamespace(rms_norm_eps=1e-6),
        layer_scalar=torch.ones(1),
        input_layernorm=nn.Identity(),
        post_attention_layernorm=nn.Identity(),
        pre_feedforward_layernorm=nn.Identity(),
        pre_feedforward_layernorm_2=nn.Identity(),
        post_feedforward_layernorm_1=norm,
        post_feedforward_layernorm_2=norm,
        post_feedforward_layernorm=norm,
        router=lambda x: (None, None, None),
        self_attn=lambda **kwargs: (torch.zeros_like(x), None),
    )
    monkeypatch.setenv("HALO_OPT_GEMMA4_BRANCH_OVERLAP", "1")
    monkeypatch.setenv("HALO_OPT_GEMMA4_GRAPH", "1")
    monkeypatch.setenv("HALO_OPT_GEMMA4_DENSE_FP8", "0")
    assert dense.install_gemma_dense([layer]) == 1
    monkeypatch.setattr(dense, "capability", lambda device: (9, 0))
    monkeypatch.setattr(dense, "_glu_forward", lambda g, u, combine: gelu_tanh_mul_eager(g, u))
    monkeypatch.setattr(decoder.GemmaResidual, "apply", residual)
    monkeypatch.setattr(mlp._halo_graph_pool, "run", lambda op, *args, **kwargs: op(*args, **kwargs))
    args = (layer, x, None, None, None, None, None, None)
    with patch.object(torch.Tensor, "is_cuda", True):
        if fail:
            with pytest.raises(RuntimeError, match="transport failure"):
                decoder._decoder(*args)
        else:
            assert torch.equal(decoder._decoder(*args), gold)
    assert streams == ["fork", "side", "side", "enter", "exit", "experts", "join"] + (
        [] if fail else ["residual"]
    )


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_shared_geglu_records_dense_stream_on_all_live_tensors(monkeypatch, grad_enabled):
    """Every tensor in live (both y and gu) must record dense_stream, including under no_grad checkpointing."""
    mlp = _MLP().bfloat16()
    x = torch.randn((1, 3, 8), dtype=torch.bfloat16, requires_grad=grad_enabled)
    gold = mlp(x).detach()
    layer = SimpleNamespace(mlp=mlp)

    monkeypatch.setenv("HALO_OPT_GEMMA4_GRAPH", "1")
    monkeypatch.setenv("HALO_OPT_GEMMA4_DENSE_FP8", "0")
    scope = SimpleNamespace(grad_enabled=True)
    assert dense.install_gemma_dense([layer], checkpoint_scope=lambda: scope) == 1
    monkeypatch.setattr(dense, "capability", lambda device: (9, 0))
    monkeypatch.setattr(dense, "_glu_forward", lambda g, u, combine: gelu_tanh_mul_eager(g, u))

    parent = SimpleNamespace(wait_stream=lambda other: None)
    side = SimpleNamespace(wait_stream=lambda other: None)
    recorded = []
    live_info = {}

    @contextmanager
    def activate(stream):
        assert stream is side
        yield

    def record(tensor, stream):
        recorded.append((tensor.data_ptr(), tuple(tensor.shape), stream))

    def run_pool(op, *args, **kwargs):
        live = kwargs["live"]
        live_info["ptrs"] = [t.data_ptr() for t in live]
        live_info["shapes"] = [tuple(t.shape) for t in live]
        live_info["gu_ref"] = weakref.ref(live[1])
        live_info["recorded_before_run"] = list(recorded)
        return op(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: parent)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "stream", activate)
    monkeypatch.setattr(torch.Tensor, "record_stream", record)
    monkeypatch.setattr(mlp._halo_graph_pool, "run", run_pool)

    with patch.object(torch.Tensor, "is_cuda", True), torch.set_grad_enabled(grad_enabled):
        out = mlp(x, dense_stream=side)

    assert torch.equal(out.detach(), gold)
    assert live_info["shapes"] == [(3, 8), (2, 3, 4)]
    expected = list(zip(live_info["ptrs"], live_info["shapes"], (side, side), strict=True))
    assert live_info["recorded_before_run"] == expected
    assert recorded == expected
    if grad_enabled:
        assert live_info["gu_ref"]() is not None
    else:
        assert live_info["gu_ref"]() is None


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("retained", [True, False])
def test_down_gradient_overlaps_input_grad_and_reverse_dispatch(streams, monkeypatch, early, retained):
    x = torch.tensor([[1.0, 2.0]])
    gu = torch.tensor([[2.0, 3.0]])
    act = gu[:, :1] * gu[:, 1:]
    down = torch.tensor([[4.0, 5.0]])
    up = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    slots = torch.zeros(1, dtype=torch.int64)
    y = act @ down
    grad = torch.tensor([[1.0, -1.0]])
    event = SimpleNamespace(current_stream_wait=lambda: streams.append("wait"))

    def reverse(dx, dr, handle):
        streams.append("reverse")
        return dx, dr, event

    def project(ctx, a, w, ends, **kwargs):
        streams.append("down_dx" if w is down else "gate_dx")
        return a @ w.T

    def wgrad(ctx, a, dy, ends):
        streams.append("down_dw" if a.shape[1] == 1 else "gate_dw")
        return a.T @ dy

    def glu(g, u, da, dg, du, activation, *, act):
        dg.copy_(u * da)
        du.copy_(g * da)
        if act is not None:
            act.copy_(g * u)

    ctx = SimpleNamespace(
        backend=SimpleNamespace(combine_backward=lambda grad, handle: grad, dispatch_backward_async=reverse),
        handle=None,
        empty=False,
        packed=True,
        rebuild=False,
        regather=False,
        early_dw=early,
        counts=None,
        activation=None,
        native=False,
        maybe_clear_saved_tensors=lambda: None,
        saved_tensors=(x, None, up, down, gu, y, None, slots, slots, slots, None, None, act if retained else None),
    )

    def route(dy, y, sw, idx, *, reuse_output):
        assert not reuse_output
        return dy, (dy * y).sum()

    monkeypatch.setattr(block, "packed_route_grads", route)
    monkeypatch.setattr(block, "gather_reduce_rows", lambda rows, inv: rows)
    monkeypatch.setattr(block, "_project", project)
    monkeypatch.setattr(block, "_wgrad", wgrad)
    monkeypatch.setattr(block, "_glu_backward", glu)
    with patch.object(torch._C._autograd, "_get_current_graph_task_keep_graph", return_value=True):
        dx, _, dr, dup, ddown, _ = block.GemmaExpertBlock.backward(ctx, grad)
    assert torch.equal(dx, torch.tensor([[-3.0, -2.0]]))
    assert torch.equal(dup, x.T @ dx) and torch.equal(ddown, act.T @ grad)
    assert dr == (grad * y).sum()
    if early:
        assert streams == ([] if retained else ["down_dx"]) + [
            "fork",
            "side",
            "side",
            "side",
            "enter",
            "down_dw",
            "exit",
            "main",
            *([] if not retained else ["down_dx"]),
            "gate_dx",
            "reverse",
            "gate_dw",
            "wait",
            "join",
        ]
    else:
        assert streams == ["down_dx", "gate_dx", "reverse", "down_dw", "gate_dw", "wait"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
