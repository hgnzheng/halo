"""Compile the two BF16 operand layouts for Hopper and check packing with Triton's CPU interpreter."""

import os
import subprocess
import sys

import pytest
import torch

from halo.kernels.moe_chunk_merge import (
    ExpertRows,
    expert_destination_kernel,
    expert_destinations,
    pack_operands_kernel,
)
from tests.cpu.kernels.test_gdn_chunk import assemble


@pytest.mark.parametrize("k,n", [(512, 2048), (2048, 1024)])
def test_sm90_pack(k, n, tmp_path):
    types = ["*bf16"] * 4 + ["*i32"] * 2 + ["*bf16"] * 2 + ["i32", "constexpr", "constexpr"]
    assemble(pack_operands_kernel, types, {"K": k, "N": n}, 4, tmp_path)


@pytest.mark.parametrize("ids", ["*i32", "*i64"])
def test_sm90_destinations(ids, tmp_path):
    types = ["*i64", ids, "*i32", "*i64", "*i32", "*i32", "*i32", "i32", "i32", "i32"]
    assemble(expert_destination_kernel, types, {}, 4, tmp_path)


def _check_destinations():
    rng = torch.Generator().manual_seed(84)
    for rank, dtype in ((0, torch.int32), (7, torch.int64)):
        halves = []
        for counts in ([0, 72, 1, 0, 13, 7, 0, 5], [7, 6, 9, 0, 0, 0, 11, 134]):
            prefix = torch.zeros(8, 8, dtype=torch.int32)
            prefix[:, rank] = torch.tensor(counts).cumsum(0)
            ids = torch.randint(0, 30, (sum(counts) * 3,), dtype=dtype, generator=rng)
            ids[:75] = 0
            experts, slots = ids.sort(stable=True)
            offsets = torch.bincount(experts, minlength=32).cumsum(0, dtype=torch.int32)
            halves.append(ExpertRows(slots // 3, experts, offsets, prefix))
        expected = expert_destinations(*halves, rank)
        for second, (rows, other) in enumerate((halves, halves[::-1])):
            n = len(rows.tokens)
            dest = torch.full((n,), -1, dtype=torch.int32)
            expert_destination_kernel[((n + 127) // 128,)](
                rows.tokens,
                rows.experts,
                rows.prefix,
                other.tokens,
                other.offsets,
                other.prefix,
                dest,
                rank,
                n,
                second,
            )
            assert torch.equal(dest, expected[second])


def test_interleave_pairs():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    script = "from tests.cpu.kernels.test_moe_weight_operands import check_interleaving; check_interleaving()"
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


def check_interleaving():
    _check_destinations()
    for k, n in ((512, 2048), (2048, 1024)):
        x, g = (torch.randn(17, w).bfloat16() for w in (k, n))
        order = torch.randperm(17, dtype=torch.int32)
        dest = order[:9].clone(), order[9:].clone()
        y, h = torch.empty_like(x), torch.empty_like(g)
        pack_operands_kernel[(17,)](x[:9], x[9:], g[:9], g[9:], *dest, y, h, 9, k, n, num_warps=4)
        assert torch.equal(y[order], x) and torch.equal(h[order], g)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
