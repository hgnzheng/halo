"""Native FP8 wire contract, aligned route permutation, checkpoint replay and SM90 assembly."""

import subprocess
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton
from torch.utils.checkpoint import checkpoint
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.deepep import dispatcher as dispatcher_module
from halo.distributed.expert_parallel.deepep.backends import _LegacyBackend
from halo.distributed.expert_parallel.families.qwen3_5 import EPQwen3_5MoELayer
from halo.distributed.expert_parallel.moe_layer.backward_overlap import overlapped_ep_expert_block
from halo.kernels import fp8_expert as fp8
from halo.kernels import fused_glu, moe_route_sort
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.parallelism import single_process_ep_config
from tests.common.repo import probe_findings
from tests.cpu.kernels.test_hopper_expert import _CPUDeepGEMM, _grouped_mm, _row_cast, _weight_cast
from tests.cpu.parallelism.test_qwen_ep_bwd_dw_overlap import (
    _Completion,
    _cpu_glu_backward,
    _cpu_glu_forward,
    _LocalRankBackend,
)


class _Wire(_LocalRankBackend):
    def capture(self):
        return self

    def get_dispatch_layout(self, ids, n):
        assert ids.dtype == torch.long
        return tuple(range(5))

    def dispatch(self, x, handle=None, previous_event=None, async_finish=False, **kw):
        done = SimpleNamespace(current_stream_wait=lambda: self.log.append("wait"))
        if handle is not None:
            assert handle is self.handle and x.dtype == torch.bfloat16
            self.log.append("restore" if async_finish else "dy")
            assert previous_event is (self if async_finish else None)
            original = x.index_select(0, handle.rows)
            if async_finish:
                pending = torch.full_like(original, float("nan"))
                done = _Completion(self.log, (pending,), (original,))
                original = pending
            return original, None, None, None, None, done
        assert kw["expert_alignment"] == 128 and async_finish and previous_event is self
        assert kw["num_tokens_per_rank"] == 0 and kw["num_tokens_per_expert"] == 2
        assert isinstance(x, tuple)
        q, sf = x
        assert q.dtype == torch.float8_e4m3fn and sf.dtype == torch.float32
        assert sf.shape == (len(q), q.size(1) // 128) and sf.is_contiguous()
        scales, ids, weights, handle, counts = self.dispatch_forward(sf, kw["topk_idx"], kw["topk_weights"])
        values = q.view(torch.uint8).index_select(0, handle.rows).view(q.dtype)
        return (values, scales), ids, weights, [(n + 127) // 128 * 128 for n in counts], handle, done

    def combine(self, x, handle, topk_weights, previous_event=None, async_finish=False):
        assert x.dtype == torch.bfloat16
        if async_finish:
            assert previous_event is self
            return self.dispatch_backward_async(x, topk_weights, handle)
        return self.combine_forward(x, topk_weights, handle), None, None


def _compare(ids, fp8_dx, reentrant, keep_gate, large_tail):
    rng = torch.Generator().manual_seed(141)
    ids = torch.tensor(ids)
    x, gates, up, down = [
        torch.randn(shape, generator=rng).to(dtype).mul_(0.15).requires_grad_()
        for shape, dtype in (
            ((len(ids), 256), torch.bfloat16),
            (ids.shape, torch.float32),
            ((3, 256, 256), torch.float32),
            ((3, 128, 256), torch.float32),
        )
    ]
    dy = torch.randn(x.shape, generator=rng).bfloat16()
    owner = EPQwen3_5MoELayer.__new__(EPQwen3_5MoELayer)
    owner._init_ep_state(single_process_ep_config(3, fp32_experts=True, experts_fsdp_managed=False), 256)
    owner.ep_size = 8
    owner._hf_fp8_moe = owner._use_grouped_mm = owner._expert_kernels_warmed = True
    owner._fused_glu_mul = fused_glu.GluCombine.silu()
    owner._halo_gate_byte_cap = (1 << 30) if keep_gate else 0
    owner.dispatcher._noop = False
    owner.gate_up_proj, owner.down_proj = up, down
    with pytest.MonkeyPatch.context() as m:
        m.setenv("HALO_OPT_HF_FP8_DX", str(int(fp8_dx)))
        m.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", str(1 if large_tail else 10000000))
        m.setattr(dispatcher_module, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
        m.setattr(fp8, "_backend", _CPUDeepGEMM)
        m.setattr(fp8, "cast_weight_blocks_to_fp8", _weight_cast)
        m.setattr(fp8, "cast_rows_to_fp8", _row_cast)
        m.setattr(F, "grouped_mm", _grouped_mm)
        m.setattr(fused_glu, "_glu_forward", _cpu_glu_forward)
        m.setattr(fused_glu, "_glu_backward", _cpu_glu_backward)
        m.setattr(owner, "_can_use_fused_packed_moe_tail", lambda _: True)
        serial = _LocalRankBackend(owner.dispatcher, [], supports_async=True)
        owner.dispatcher.backend = serial
        recv = serial.dispatch_forward(x.detach(), ids, gates.detach())
        plan = moe_route_sort.build_routing_sort_plan(recv[1], 3, recv[-1])
        params = (x, gates, up, down)
        expected = overlapped_ep_expert_block(*params, recv, owner, plan)
        want = torch.autograd.grad(expected, params, dy, allow_unused=True)
        owner._hf_fp8_dispatch = True
        backend = _LegacyBackend(owner.dispatcher)
        log = []
        backend._arena = SimpleNamespace(buffer=_Wire(owner.dispatcher, log, supports_async=True))
        m.setattr(backend, "ensure", lambda *args, **kwargs: None)
        owner.dispatcher.backend = backend

        def no_repack(*args):
            pytest.fail("native FP8 dispatch took the padding-copy path")

        m.setattr(fp8, "_row_layout", no_repack)

        def block(data, routing):
            return owner._dispatch_compute_combine(data, ids, routing, data.dtype)

        if reentrant is None:
            result = block(x, gates)
        else:
            result = scoped_checkpoint_func(partial(checkpoint, use_reentrant=reentrant))(block, x, gates)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        got = torch.autograd.grad(result, params, dy, allow_unused=True) if reentrant is not True else None
        if got is None:
            result.backward(dy)
            got = tuple(p.grad for p in params)
        for observed, target in zip(got, want, strict=True):
            if target is None:
                assert observed is None
            else:
                torch.testing.assert_close(observed, target, rtol=0, atol=0)
        assert log == ["dispatch", "wait", "combine", "dy", "restore", "wait", "reverse_combine_async", "wait"]


def _route_cases():
    rng = torch.Generator().manual_seed(97)
    for n, width in [(1, 128), (128, 256), (129, 2048), (257, 128)]:
        ids = torch.tensor([[1, 3, -1]]).expand(n, 3).clone()
        ids[1::2, 2] = 4
        counts = torch.bincount(ids[ids >= 0], minlength=6)
        padded = ((counts + 127) // 128 * 128).tolist()
        plan = moe_route_sort.aligned_fp8_routing_plan(ids, tuple(padded))
        assert plan.offsets.tolist() == torch.tensor(padded).cumsum(0).tolist()
        x = torch.randn(n, width, generator=rng)
        q, sf = _row_cast(x, torch.arange(n), width, 1e-4)
        if n == 129:
            sf = sf.T.contiguous().T
        out, scale = fp8.route_fp8((q, sf), plan)
        assert scale.stride(0) == 1
        assert scale.stride(1) == len(out)
        start = 0
        expected_dest = torch.full_like(ids, sum(padded))
        for expert, count in enumerate(padded):
            tokens, columns = torch.where(ids == expert)
            end = start + len(tokens)
            assert torch.equal(out[start:end].view(torch.uint8), q.view(torch.uint8)[tokens])
            assert torch.equal(scale[start:end], sf[tokens])
            assert out[end : start + count].view(torch.uint8).count_nonzero() == 0
            expected_dest[tokens, columns] = torch.arange(start, end)
            start += count
        assert torch.equal(plan.destinations.reshape_as(ids), expected_dest)
        assert torch.equal(plan.inv_map, expected_dest.sort(dim=-1).values)
    with pytest.raises(RuntimeError, match="DeepEP receive counts"):
        moe_route_sort.aligned_fp8_routing_plan(ids, (0,) * 6)


@pytest.mark.parametrize(
    "probe",
    [
        "_route_cases()",
        "_compare(MIXED_ROUTES, False, None, False, False)",
        "_compare(MIXED_ROUTES, False, True, False, True)",
        "_compare(MIXED_ROUTES, True, True, True, False)",
        "_compare(MIXED_ROUTES, True, False, False, True)",
        "_compare(REMOTE_ROUTES, True, True, False, False)",
    ],
)
def test_native_dispatch(probe):
    script = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.parallelism.test_hopper_dispatch import _route_cases, _compare
from tests.cpu.parallelism.test_qwen_ep_bwd_dw_overlap import MIXED_ROUTES, REMOTE_ROUTES
{probe}
print("FP8_OK")
"""
    assert probe_findings(script, "FP8_OK") == []


def test_reject_malformed_alignment():
    with pytest.raises(ValueError, match="128-aligned"):
        moe_route_sort.aligned_fp8_routing_plan(torch.tensor([[1]]), (0, 127))


@pytest.mark.parametrize("route", [True, False], ids=["route", "scan"])
def test_offline_sm90_dispatch(route, tmp_path):
    if route:
        kernel = fp8._route_fp8_kernel
        types = ["*u8", "*fp32", "*i64", "*i64", "*u8", "*fp32", "i32", "i32", "i32"]
        constexpr = {"BLOCK": 16, "WIDTH": 2048}
    else:
        kernel = moe_route_sort._aligned_scan_kernel
        types = ["*i32"] * 4 + ["i32"] * 3
        constexpr = {"E_PAD": 32, "CHUNK": 64}
    signature = dict(zip(kernel.arg_names, types, strict=False))
    signature.update(dict.fromkeys(constexpr, "constexpr"))
    binary = triton.compile(
        ASTSource(kernel, signature, constexpr),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": 1 if route else 4},
    )
    ptx = tmp_path / "kernel.ptx"
    ptx.write_text(binary.asm["ptx"])
    assert ".target sm_90" in binary.asm["ptx"]
    log = subprocess.run(
        [get_ptxas().path, "-v", "--regAllocOptLevel=2", "-arch=sm_90a", ptx, "-o", tmp_path / "kernel.cubin"],
        capture_output=True,
        check=True,
        text=True,
    ).stderr
    print(log)
    assert "0 bytes spill stores, 0 bytes spill loads" in log


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
