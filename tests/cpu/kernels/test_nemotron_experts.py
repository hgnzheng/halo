"""Offline compilation and CPU checks of the Lightning expert kernels."""

from unittest.mock import patch

import pytest
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime import interpreter

from halo.kernels import ep8_fp8, moe_permute, moe_route_sort, nemotron_experts
from tests.common.repo import probe_findings
from tests.cpu.kernels.nemotron_triton import bf16_casts


def _compile(kernel, args, warps=4):
    assert len(args) == len(kernel.arg_names)
    values = dict(zip(kernel.arg_names, args, strict=True))
    signature = {k: v if isinstance(v, str) else "constexpr" for k, v in values.items()}
    constants = {k: v for k, v in values.items() if not isinstance(v, str)}
    source = ASTSource(fn=kernel, signature=signature, constexprs=constants)
    asm = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": warps}).asm
    assert ".target sm_90" in asm["ptx"] and asm["cubin"]
    return asm


@pytest.mark.parametrize("width", [2688, 2816])
def test_fp8_wire_and_scatter_compile(width):
    b, f, q = "*bf16", "*fp32", "*fp8e4nv"
    _compile(ep8_fp8._pack_rows, [b, None, q, f, 2688, width, 2688, width // 128, 1, 128, False])
    _compile(ep8_fp8._gather_fp8, [q, f, "*i64", q, f, 2688, width, width // 128])
    _compile(nemotron_experts._scatter_grads, [b, b, b, "*i64", "*i32", b, f, "i32", width, 2688, 1024])


@pytest.mark.parametrize(
    "m,n,stride,scales",
    [
        (2688, 1856, 2688, 21),
        (2688, 1856, 2816, 22),
        (1856, 2688, 1856, 0),
        (1856, 2688, 1920, 0),
    ],
)
def test_ragged_dw_compiles(m, n, stride, scales):
    x = ["*fp8e4nv", "*fp32", "*i64"] if scales else ["*bf16", None, None]
    asm = _compile(
        nemotron_experts._ragged_dw, [*x, "*bf16", "*i32", "*i32", "*bf16", m, n, stride, scales, 64, 128, 32]
    )
    assert "mma" in asm["ptx"]


def test_plan_compiles():
    i, l = "*i32", "*i64"
    for weighted in (True, False):
        _compile(moe_permute._gather_reduce_kernel, ["*bf16", "*bf16", l, "*bf16", "i32", "i32", 6, weighted, 1024])
    _compile(nemotron_experts._permute_gates, ["*fp32", i, "*bf16", "i32", "i32", 256])
    _compile(moe_route_sort._histogram_kernel, [l, i, "i32", "i32", 6, 8, 128, 16])
    _compile(moe_route_sort._scan_kernel, [i, i, i, i, "i32", "i32", "i32", 16, 128, 128])
    _compile(moe_route_sort._place_kernel, [l, i, i, i, l, i, l, l, "i32", "i32", "i32", 6, 8, 128, 16, 10])


@pytest.mark.parametrize("k,n", [(2688, 1856), (1856, 2688)])
def test_projection_packing_compiles(k, n):
    q, f = "*fp8e4nv", "*fp32"
    kp, np = triton.cdiv(k, 128) * 128, triton.cdiv(n, 128) * 128
    _compile(ep8_fp8._pack_rows, ["*bf16", None, q, f, k, kp, k, 1, None, 128, False])
    if k == 1856:
        _compile(ep8_fp8._pack_rows, ["*bf16", None, q, f, k, kp, kp, 1, None, 128, True])
    for sk, sn, rev, rev_sf in ((n, 1, q, f), (n, 1, None, None), (1, k, None, None)):
        _compile(ep8_fp8._pack_weight, ["*bf16", q, f, rev, rev_sf, k, n, kp, np, k * n, sk, sn], warps=16)


def _check_gate_gather_and_adjoint_scatter(seed):
    torch.manual_seed(seed)
    ids = torch.randint(-2, 2, (11, 6)).clamp_min(-1)
    counts = torch.bincount(ids[ids >= 0], minlength=16).tolist()
    plan = moe_route_sort.aligned_plan(ids, counts)
    w = torch.rand(ids.shape)
    gates = torch.empty(len(plan.token_indices), dtype=torch.bfloat16)
    # Exact BF16 products over a long row with non-contiguous input and zero-filled padding.
    dy = torch.randint(-4, 5, (11, 2816)).bfloat16()[:, :2688]
    y = torch.randint(-4, 5, (len(gates), 2688)).bfloat16()
    de, dw = torch.empty_like(y), torch.zeros_like(w)
    with bf16_casts():
        nemotron_experts._permute_gates[(triton.cdiv(len(gates), 256),)](
            w, plan.sorted_slots, gates, w.numel(), len(gates), 256
        )
        nemotron_experts._scatter_grads[(len(gates),)](
            dy, y, gates, plan.token_indices, plan.sorted_slots, de, dw, w.numel(), 2816, 2688, 1024
        )
    assert torch.equal(gates, plan.permute_weights(w).bfloat16())
    ref_de, ref_dw = nemotron_experts.scatter_grads(dy, y, gates, plan.token_indices, plan.sorted_slots, w.shape)
    assert torch.equal(de, ref_de)
    assert torch.equal(dw, ref_dw)


def _check_ragged_reduction(seed):
    torch.manual_seed(seed)
    ends = torch.tensor([128, 128, 256, 384], dtype=torch.int32)
    live = torch.tensor([35, 128, 129, 325], dtype=torch.int32)
    # Include full and partial K tiles, an empty expert and poison in aligned tails.
    x = torch.randn(384, 128).bfloat16()[:, :72]
    dy = torch.randn(384, 80).bfloat16()
    for last, stop in zip(live, ends, strict=True):
        dy[last:stop] = torch.nan
    rows = torch.randint(0, 11, (384,))
    packet = torch.randint(-7, 8, (11, 384)).to(torch.float8_e4m3fn)[:, :256]
    sf = torch.rand(11, 3)[:, :2]
    decoded = (packet.float() * sf.repeat_interleave(128, 1)).bfloat16()[rows]
    compact = torch.cat([torch.arange(start, stop) for start, stop in zip([0, *ends[:-1]], live, strict=True)])
    offsets = (live - torch.tensor([0, 128, 128, 256])).cumsum(0, dtype=torch.int32)
    got = nemotron_experts.ragged_dw(x[compact], dy[compact], offsets, offsets)
    expected = torch.stack(
        [x[start:stop].T @ dy[start:stop] for start, stop in zip([0, *ends[:-1]], live, strict=True)]
    ).bfloat16()
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    # Triton 3.6 passes BF16 storage bits to numpy.matmul. Decode only its inputs.
    original = interpreter.interpreter_builder.create_dot

    def dot(a, b, *args):
        def unpack(t):
            assert t.dtype == tl.bfloat16
            values = torch.from_numpy(t.data.copy()).view(torch.bfloat16).float()
            return interpreter.TensorHandle(values.numpy(), tl.float32)

        return original(unpack(a), unpack(b), *args)

    with bf16_casts(), patch.object(interpreter.interpreter_builder, "create_dot", dot):
        for source, operand, kwargs in (
            (x, x.relu().square(), {"relu2": True}),
            (packet, decoded, {"scales": sf, "rows": rows}),
        ):
            got = nemotron_experts.ragged_dw(source, dy, ends, live, **kwargs)
            expected = torch.stack(
                [
                    operand[start:stop].T.float() @ dy[start:stop].float()
                    for start, stop in zip([0, *ends[:-1]], live, strict=True)
                ]
            ).bfloat16()
            torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_five_seed_interpreter_parity():
    script = """
import os
os.environ['TRITON_INTERPRET'] = '1'
from tests.cpu.kernels import test_nemotron_experts as checks
checks._check_aligned_plan()
checks._check_packet()
for seed in range(5):
    checks._check_ragged_reduction(seed)
    checks._check_gate_gather_and_adjoint_scatter(seed)
print("EXPERT_FINDINGS:")
"""
    assert probe_findings(script, "EXPERT_FINDINGS:") == []


def _check_aligned_plan():
    ids = torch.full((141, 6), -1, dtype=torch.long)
    ids[:, 0], ids[:4, 1], ids[40:115, 3] = 0, 4, 7
    counts = torch.bincount(ids[ids >= 0], minlength=16).tolist()
    expected = moe_route_sort.aligned_plan(ids, counts)
    slots = torch.arange(ids.numel(), dtype=torch.int32).view_as(ids)
    padded = tuple((n + 127) // 128 * 128 for n in counts)
    rows, order, groups, bounds, inv = moe_route_sort._CountingSort.apply(slots, ids, 16, padded, 128)
    for got, ref in zip((rows, order, groups, bounds[:16], inv, bounds[16:]), expected, strict=True):
        assert torch.equal(got, ref)


def _check_packet():
    torch.manual_seed(0)
    x = torch.randn(4, 2688).bfloat16()
    x[0].zero_()
    pre = torch.randn(4, 1920).bfloat16()[:, :1856]
    expected, scales = ep8_fp8.pack_dispatch(torch.nn.functional.pad(pre.relu().square(), (0, 64)), 1920)
    q = torch.empty_like(expected)
    s = torch.empty_like(scales.T.contiguous()).T
    with bf16_casts():
        ep8_fp8._pack_rows[(4, 15)](pre, None, q, s, 1856, 1920, 1920, 1, None, 128, True)
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(s, scales)
    for width in (2688, 2816):
        data, sf = ep8_fp8.pack_dispatch(x, width)
        assert data.nbytes + sf.nbytes == 4 * width * 33 // 32
        assert torch.equal(data.float()[:, 2688:], torch.zeros(4, width - 2688))
        scales = (x.float().unflatten(1, (-1, 128)).abs().amax(-1) / 448).clamp_min(1e-12)
        assert torch.equal(sf[:, :21], scales)
        rows = torch.tensor([1, 0, 2, 1, 3])
        q, s = ep8_fp8.gather_fp8((data[:, :2688], sf[:, :21]), rows)
        assert torch.equal(q.float(), data.float()[rows, :2688])
        assert torch.equal(s, scales[rows]) and s.stride(0) == 1
        decoded = q.float() * s.repeat_interleave(128, 1)
        assert (decoded - x[rows]).norm() < 0.07 * x[rows].float().norm()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
