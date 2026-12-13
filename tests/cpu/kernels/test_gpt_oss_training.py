"""Exercise GPT-OSS BF16 storage boundaries and backward through the Triton interpreter."""

import os
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.fused_glu import ExpertBiasedGLU, GluCombine, _InterleavedSwiGLU
from halo.kernels.gpt_oss_attention import residual_norm_rope
from halo.kernels.linear_ce import linear_ce_sum
from tests.common.repo import REPO_ROOT


def _compare(actual, expected, leaves):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-6)
    gradients = tuple(torch.randn_like(t) for t in actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, leaves, gradients),
        torch.autograd.grad(expected, leaves, gradients),
        atol=1e-5,
        rtol=1e-5,
    )


def _expert_and_attention():
    torch.manual_seed(7)
    pair = torch.randn(3, 130, dtype=torch.bfloat16, requires_grad=True)
    combine = GluCombine.gptoss(1.702, 7.0)
    gate, up = pair[:, ::2], pair[:, 1::2]
    bg, bu = (torch.randn(2, 65, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    ids = torch.tensor([0, 1, 1])
    for biased in (False, True):
        if biased:
            actual = ExpertBiasedGLU.apply(gate, up, bg, bu, ids, combine)
            g, u, leaves = gate + bg[ids], up + bu[ids], (pair, bg, bu)
        else:
            actual = _InterleavedSwiGLU.apply(pair, combine)
            g, u, leaves = gate, up, (pair,)
        clamped = g.float().clamp(max=7)
        expected = (clamped * torch.sigmoid(1.702 * clamped) * (u.float().clamp(-7, 7) + 1)).bfloat16()
        _compare((actual,), (expected,), leaves)

    x, r = (torch.randn(1, 3, 65, dtype=torch.bfloat16, requires_grad=True) for _ in range(2))
    w = torch.randn(65, requires_grad=True)
    q, k = (torch.randn(1, 3, n, 64, dtype=torch.bfloat16, requires_grad=True) for n in (2, 1))
    c, s = (torch.randn(1, 3, 32, dtype=torch.bfloat16) for _ in range(2))
    outputs = residual_norm_rope(x, r, w, q=q, k=k, cos=c, sin=s)
    z = (x + r).float()
    normalized = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5) * w
    rotated = []
    for t in (q, k):
        a, b = t.chunk(2, -1)
        cos, sin = c.unsqueeze(2), s.unsqueeze(2)
        rotated.append(torch.cat((a * cos - b * sin, b * cos + a * sin), -1))
    _compare(outputs, (normalized.bfloat16(), x + r, *rotated), (x, r, w, q, k))


def _head():
    torch.manual_seed(32)
    x = torch.randn(9, 32, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(259, 32, dtype=torch.bfloat16, requires_grad=True)
    target = torch.tensor([0, 1, 2, -100, 3, 4, 5, 6, 258])
    loss, hits, entropy = linear_ce_sum(x, w, target, chunk=4)
    logits = F.linear(x, w).float()
    ref = F.cross_entropy(logits, target, reduction="sum")
    assert hits == (logits.argmax(-1) == target).sum()
    torch.testing.assert_close(entropy, -(logits.softmax(-1) * logits.log_softmax(-1))[target != -100].sum())
    torch.testing.assert_close(loss, ref)
    first = torch.autograd.grad(loss, (x, w), retain_graph=True)
    torch.testing.assert_close(first, torch.autograd.grad(ref, (x, w)))
    torch.testing.assert_close(torch.autograd.grad(loss, (x, w)), first, rtol=0, atol=0)


def test_gpt_oss_training_kernels():
    # Set interpreter mode before importing Triton, without changing other tests' kernel definitions.
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"from {__name__} import _expert_and_attention, _head\n_expert_and_attention()\n_head()",
        ],
        check=True,
        cwd=REPO_ROOT,
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
