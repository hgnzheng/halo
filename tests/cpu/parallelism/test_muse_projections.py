"""Compare local MLP gradients and the capped, exchanged vocabulary against dense oracles."""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from halo.distributed.tensor_parallel.muse_glimmer.checkpoint_budget import ReplayBudget
from halo.distributed.tensor_parallel.muse_glimmer.loss import head_loss, target_rows
from halo.distributed.tensor_parallel.muse_glimmer.projections import PairedColumns
from halo.distributed.tensor_parallel.muse_glimmer.scores import Score


def entropy(x):
    return -(x.softmax(-1) * x.log_softmax(-1)).sum(-1)


def _rank(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        torch.manual_seed(125)
        mesh = DeviceMesh("cpu", [0, 1])
        hidden = torch.randn(2, 6, 8, requires_grad=True)
        gate, up = [torch.randn(12, 8, requires_grad=True) for _ in range(2)]
        local = [weight.chunk(2)[rank].detach().requires_grad_() for weight in (gate, up)]
        cols = PairedColumns.apply(hidden, *local, mesh.get_group(), False)
        act = F.silu(cols[0]) * cols[1]
        expected = F.silu(F.linear(hidden, gate)) * F.linear(hidden, up)
        assert torch.allclose(act, expected.chunk(2, -1)[rank])
        grads = torch.autograd.grad(act.sum(), (hidden, *local))
        ref = torch.autograd.grad(expected.sum(), (hidden, gate, up))
        torch.testing.assert_close(grads[0], ref[0])
        for g, r in zip(grads[1:], ref[1:], strict=True):
            torch.testing.assert_close(g, r.chunk(2)[rank])

        full = torch.randn(16, 8, requires_grad=True)
        weight = DTensor.from_local(full.detach().chunk(2)[rank], mesh, (Shard(0),)).requires_grad_()
        for n in (0, 1, 5, 10):
            labels = torch.full((2, 6), -100, dtype=torch.long)
            labels[:, 1:] = torch.where(torch.arange(10).view(2, 5) < n, torch.arange(10).view(2, 5), -100)
            index = target_rows(labels)
            targets = labels[:, 1:].reshape(-1)
            loss, correct, ent, count = head_loss(hidden, weight, (targets, index), 0.7, 2.0, 13, entropy, tile=4)
            logits = (F.linear(hidden[:, :-1], full) * 0.7 / 2.0).tanh().reshape(-1, 16) * 2.0
            ref_loss = F.cross_entropy(logits, targets, reduction="sum") / 13
            assert count == n
            torch.testing.assert_close(loss, ref_loss)
            torch.testing.assert_close(ent, entropy(logits[index]).sum())
            assert correct == (logits.argmax(-1) == targets).sum()
            dx, dw = torch.autograd.grad(loss, (hidden, weight))
            rx, rw = torch.autograd.grad(ref_loss, (hidden, full))
            torch.testing.assert_close(dx, rx)
            torch.testing.assert_close(dw.to_local(), rw.chunk(2)[rank])
    finally:
        dist.destroy_process_group()


def test_two_rank_full_gradients(tmp_path):
    torch.multiprocessing.start_processes(_rank, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


@pytest.mark.parametrize("scale,cap", [(0.125, 2.0), (1.0, 12.0)])
def test_score_chain_rule(monkeypatch, scale, cap):
    quack = pytest.importorskip("quack.linear_cross_entropy")

    def cpu_ce(x, targets, _target_logit, losses, _lse, grad, _weights, ignore_index):
        losses.copy_(F.cross_entropy(x, targets, reduction="none"))
        grad.copy_(x.softmax(-1) - F.one_hot(targets.clamp_min(0), x.size(-1)))
        grad[targets == ignore_index] = 0

    monkeypatch.setattr(quack, "cross_entropy_fwd_out", cpu_ce)
    raw = torch.randn(7, 32, requires_grad=True)
    labels = torch.tensor([1, 2, 3, 4, -100, 0, 0])
    loss, _, ent = Score.apply(raw, labels, scale, cap, entropy, False)
    logits = (raw * scale / cap).tanh() * cap
    reference = F.cross_entropy(logits, labels, reduction="sum")
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(ent, entropy(logits)[labels != -100].sum())
    torch.testing.assert_close(torch.autograd.grad(loss / 13, raw), torch.autograd.grad(reference / 13, raw))


def test_budget():
    assert ReplayBudget(0, 0, 1, 1).count(52) == 0
    assert ReplayBudget(144, 8, 2, 1).count(52) == 52
    assert ReplayBudget(144, 10, 4, 2).count(52) == 32


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
