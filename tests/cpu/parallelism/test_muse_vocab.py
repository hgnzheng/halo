"""Two-way vocabulary loss against dense BF16 softcapping, including uneven token and vocabulary tails."""

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from halo.distributed.tensor_parallel.muse_glimmer import vocabulary
from halo.distributed.tensor_parallel.muse_glimmer.loss import head_loss, target_rows
from tests.common.repo import probe_findings


def _case(mesh, rank, n):
    hidden = torch.randn(2, 11, 16, dtype=torch.bfloat16, requires_grad=True)
    full = torch.randn(38, 16, dtype=hidden.dtype)
    if n == 1:
        full.zero_()
    local = full.chunk(2)[rank]
    weight = DTensor.from_local(local, mesh, (Shard(0),)).requires_grad_()
    labels = torch.randint(0, len(full), (2, 11))
    labels[0, 1] = 0
    labels[:, 1:].masked_fill_(torch.arange(20).view(2, 10) >= n, -100)
    index = target_rows(labels)
    target = labels[:, 1:].reshape(-1)
    scale, cap = 0.19611613513818404, 20.0
    denom = torch.tensor(37)
    seed = torch.tensor(-2.75)
    with patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather:
        value, correct, entropy, count = head_loss(
            hidden, weight, (target, index), scale, cap, denom, None, stream=True
        )
        assert gather.call_count == 1
        assert gather.call_args.args[1].shape == (n + n % 2 or 2, 5)
    dx, dw = torch.autograd.grad(value, (hidden, weight), seed)
    raw = F.linear(hidden[:, :-1], full).reshape(-1, len(full)).detach().requires_grad_()
    logits = ((raw * scale / cap).tanh() * cap).float()
    loss = F.cross_entropy(logits, target, reduction="sum")
    entropy_rows = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)
    assert count == n and correct == (logits.argmax(-1) == target).sum()
    torch.testing.assert_close(value, loss / denom)
    torch.testing.assert_close(entropy, entropy_rows[index].sum())
    # The incoming scalar multiplies the BF16 head derivative before the two gradient products.
    (derivative,) = torch.autograd.grad(loss, raw)
    grad = derivative.chunk(2, dim=1)[rank] * (seed / denom)
    rx = torch.zeros_like(hidden)
    rx[:, :-1] = (grad @ local).view(2, 10, 16)
    dist.all_reduce(rx)
    rw = grad.T @ hidden[:, :-1].reshape(-1, 16)
    torch.testing.assert_close(dx, rx, rtol=0, atol=0)
    torch.testing.assert_close(dw.to_local(), rw, rtol=0, atol=0)


def _long_shape(mesh, rank, batch, length):
    # Uniform logits with nonzero gradients. Every row selects the first of 16 tied vocabulary entries.
    hidden = torch.zeros(batch, length, 16, dtype=torch.bfloat16)
    hidden[:, :, 0] = 1
    local = torch.zeros(8, 16, dtype=hidden.dtype)
    local[0, 1] = 1 - rank
    weight = DTensor.from_local(local, mesh, (Shard(0),)).requires_grad_()
    n = batch * (length - 1)
    target = torch.zeros(n, dtype=torch.long)
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        value, correct, entropy, count = head_loss(
            hidden.requires_grad_(), weight, (target, torch.arange(n)), 1.0, 1.0, None, None
        )
    assert (n + n % 2, 2) in saved and (n + n % 2, 8) not in saved
    assert count == correct == n
    torch.testing.assert_close(value, torch.tensor(16.0).log())
    torch.testing.assert_close(entropy / n, value)
    dx, dw = torch.autograd.grad(value, (hidden, weight))
    expected = (torch.tensor(-15 / 16) / n).bfloat16()
    assert (dx[:, :-1, 1] == expected).all() and not dx[:, -1].any()
    if rank == 0:
        assert dw.to_local()[0, 0] == (expected.float() * n).bfloat16()


def _worker(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        with patch.object(vocabulary, "ROW_TILE", 8), patch.object(vocabulary, "VOCAB_TILE", 8):
            for seed in (42, 125, 2026, 17, 91):
                torch.manual_seed(seed)
                for n in (0, 1, 7, 8, 19, 20):
                    _case(mesh, rank, n)
        for shape in ((7, 1024), (3, 2048), (1, 8192), (1, 16384), (1, 32768)):
            _long_shape(mesh, rank, *shape)
    finally:
        dist.destroy_process_group()


def test_tp2_vocabulary(tmp_path):
    torch.multiprocessing.start_processes(_worker, (str(tmp_path / "group"),), nprocs=2, start_method="spawn")


def test_vocabulary_budget():
    assert not vocabulary.streaming_head(4096)
    for n in (6144, 7168, 8192, 16384, 32768):
        assert vocabulary.streaming_head(n)
        assert vocabulary.head_workspace(n, 6656, 202048) < n * 101024 * 4


_MARKER = "VOCABULARY_MISMATCHES:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import torch
from halo.distributed.tensor_parallel.muse_glimmer import vocabulary as v

# The Triton interpreter has no libdevice implementation.
def host_tanh(arg):
    arg.handle.data = np.tanh(arg.handle.data)
    return arg

v.tanh = host_tanh
torch.manual_seed(125)
scale, cap = 0.19611613513818404, 20.0
for width in (8192, 2720):
    raw = torch.randn(4, width, dtype=torch.bfloat16)
    raw[0, :2] = 40
    labels = torch.tensor([101024, 101024 + width - 1, -100, 3])
    seed = torch.tensor(0.125)
    stats = torch.empty(4, 5)
    ref = torch.empty_like(stats)
    v._vocabulary[(4, 1)](raw, labels, stats, seed, 101024, width, scale, cap, False, v.VOCAB_TILE)
    v._score(raw, labels, ref, scale, cap, 101024)
    torch.testing.assert_close(stats, ref, rtol=1e-5, atol=1e-4)
    normalizer = stats[:, :2].contiguous()
    expected = raw.clone()
    v._score(expected, labels, normalizer, scale, cap, 101024, seed)
    grid = (4, (width + v.GRAD_TILE - 1) // v.GRAD_TILE)
    v._vocabulary[grid](raw, labels, normalizer, seed, 101024, width, scale, cap, True, v.GRAD_TILE)
    torch.testing.assert_close(raw, expected, rtol=0.008, atol=0.0)
print("VOCABULARY_MISMATCHES:")
"""


def test_vocabulary_kernel():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
