"""Gemma EP8 transport, checkpoint replay, normalization and driver-free Hopper compilation."""

import inspect
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import triton
import triton.language as tl
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.deepep import dispatcher
from halo.distributed.expert_parallel.deepep.backends import _LegacyBackend
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.moe_layer import backward_overlap as block
from halo.kernels import fused_glu, gemma4_fused_ops, global_masked_softmax, moe_permute, moe_route_sort
from halo.kernels.gemma4_compact_ce import CompactLinearCE
from halo.kernels.gemma4_graph import DenseGraphPool
from halo.kernels.gemma4_ragged_wgrad import _ragged_dw
from halo.kernels.lowp import gemma4_dense
from halo.kernels.lowp import gemma4_expert_fp8 as fp
from halo.model_loading.liger import fused_modules
from halo.models.gradient_checkpointing import RecomputeScope


def _compile(kernel, types, warps=4, **constants):
    args = iter(types.split())
    sig = {k: "constexpr" if k in constants else next(args) for k in kernel.arg_names}
    assert next(args, None) is None
    src = ASTSource(fn=kernel, signature=sig, constexprs=constants)
    code = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": warps}).asm
    assert ".target sm_90" in code["ptx"] and code["cubin"].startswith(b"\x7fELF")


@pytest.mark.parametrize("k", [704, 1408, 2816])
@pytest.mark.parametrize("column_major", [True, False])
def test_row_cast_sm90(k, column_major):
    groups = triton.cdiv(k, 128)
    _compile(
        fp._quantize_rows,
        "*bf16 *bf16 *fp8e4nv *fp32 i32",
        K=k,
        PAD_K=128 * groups,
        S_E=0,
        S_N=k,
        S_K=1,
        N=0,
        GATHER=False,
        BLOCK=128,
        GROUPS=groups,
        R=4,
        COLUMN_MAJOR=column_major,
    )


@pytest.mark.parametrize("k,n", [(2816, 1408), (704, 2816), (2816, 704), (1408, 2816)])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_weights_sm90(k, n, dtype):
    _compile(
        fp._quantize_blocks,
        f"*{dtype} *fp8e4nv *fp32",
        N=n,
        K=k,
        NP=triton.cdiv(n, 128) * 128,
        KP=triton.cdiv(k, 128) * 128,
        S_E=n * k,
        S_N=1,
        S_K=n,
        B=128,
    )


@pytest.mark.parametrize("k,n", [(2816, 1408), (704, 2816)])
@pytest.mark.parametrize("low", [True, False])
def test_dw_sm90(k, n, low):
    _compile(
        _ragged_dw,
        "*bf16 *bf16 *i32 *bf16",
        K=k,
        N=n,
        X_ROW=k,
        X_COL=1,
        D_ROW=n,
        D_COL=1,
        BM=64,
        BN=64,
        BR=128 if low else 32,
        FP8=low,
    )


@pytest.mark.parametrize("static,alignment", [(False, 1), (False, 128), (True, 128)])
def test_scan_sm90(static, alignment):
    _compile(
        moe_route_sort._scan_kernel,
        "*i32 *i32 *i32 *i32 i32 i32 i32",
        E_PAD=16,
        CHUNK=128,
        ALIGN=alignment,
        STATIC=static,
    )


@pytest.mark.parametrize("packed", [False, True])
def test_route_sm90(packed):
    _compile(
        moe_route_sort._place_kernel,
        "*i64 *fp32 *i32 *i32 *i64 " + ("*bf16 *i32" if packed else "*fp32 *i64") + " *i64 i32 i32 i32",
        TOP_K=8,
        K_PAD=8,
        ROWS=128,
        E_PAD=16,
        LANE_BITS=10,
        STORE_SLOT=packed,
    )


@pytest.mark.parametrize("inplace", [False, True])
def test_glu_sm90(inplace):
    _compile(fp._packed_geglu_fp8, "*bf16 *fp8e4nv *fp32 i32", WIDTH=704, PAD=768, R=4, INPLACE=inplace)


@pytest.mark.parametrize("weighted", [False, True])
def test_unpermute_sm90(weighted):
    _compile(
        moe_permute._gather_reduce_kernel, "*bf16 *bf16 *i64 *bf16 i32 i32", TOP_K=8, HAS_WEIGHT=weighted, BLOCK_H=1024
    )


@pytest.mark.parametrize("topk", [0, 8])
def test_route_backward_sm90(topk):
    _compile(
        moe_permute._weighted_unpermute_bwd_kernel,
        "*bf16 *bf16 *bf16 *i64 *bf16 *fp32 i32 i32 i32",
        BLOCK_H=1024,
        ROUTE_K=topk,
    )


def test_pack_sm90():
    _compile(fp._pack_received, "*u8 *fp32 *i64 *i32 *u8 *fp32 *i32 i32 i32 i32", K=2816, R=4)


def test_restore_sm90():
    _compile(fp._restore_rows, "*fp8e4nv *fp32 *bf16 i32", K=2816, R=4)


def test_hist_sm90():
    _compile(moe_route_sort._histogram_kernel, "*i64 *i32 i32 i32", TOP_K=8, K_PAD=8, ROWS=128, E_PAD=16)


@pytest.mark.parametrize("emit", [True, False])
def test_derivative_sm90(emit):
    _compile(
        fused_glu._glu_bwd_kernel,
        "*bf16 " * 6 + "i32 " * 6 + "fp32 fp32",
        ACTIVATION=1,
        CLAMP_ACTIVATED=False,
        UP_PLUS_ONE=False,
        STORE_ACT=emit,
        BLOCK_M=1024,
        ROWS=4,
    )


@pytest.mark.parametrize("dim", [256, 512])
@pytest.mark.parametrize("backward", [True, False])
def test_rope_sm90(dim, backward):
    _compile(
        gemma4_fused_ops._gemma4_rope_kernel,
        "*bf16 " * 4 + "i32 " * 12,
        warps=2 if dim == 256 else 4,
        HALF_D=dim // 2,
        BACKWARD=backward,
        OUT_BSHD=dim == 256,
    )


def test_global_sm90():
    _compile(
        global_masked_softmax._fused_masked_softmax_fwd_kernel,
        "*fp32 *bf16 *fp32 *i1 i32 i32 i32 i32 fp32 i32 i32 i32",
        IS_CAUSAL=False,
        HAS_MASK=True,
        BLOCK_N=2048,
        OUT_IS_BF16=True,
    )


def test_global_backward_sm90():
    _compile(
        global_masked_softmax._fused_softmax_bwd_kernel,
        "*bf16 *bf16 *fp32 *i1 i32 i32 i32 fp32",
        IS_CAUSAL=False,
        BLOCK_N=2048,
    )


def test_bf16_warmups_sm90():
    _compile(gemma4_fused_ops._selected_scale_kernel, "*fp32 *i64 *bf16 *fp32 i32", BLOCK=256)
    _compile(gemma4_fused_ops._selected_scale_kernel, "*fp32 *i64 *fp32 *fp32 i32", BLOCK=256)
    _compile(fp._aligned_rows, "*i32 *i32 *i32 *i32 i32", E=16, ALIGN=128, BLOCK=256)
    _compile(
        fused_glu._glu_fwd_kernel,
        "*bf16 *bf16 *bf16 i32 i32 i32 i32 fp32 fp32",
        ACTIVATION=1,
        CLAMP_ACTIVATED=False,
        UP_PLUS_ONE=False,
        BLOCK_M=1024,
        ROWS=4,
    )
    _compile(
        moe_permute._gather_reduce_kernel, "*bf16 *fp32 *i64 *bf16 i32 i32", TOP_K=8, HAS_WEIGHT=True, BLOCK_H=1024
    )
    _compile(
        moe_permute._weighted_unpermute_bwd_kernel,
        "*bf16 *bf16 *fp32 *i64 *bf16 *fp32 i32 i32 i32",
        BLOCK_H=1024,
        ROUTE_K=0,
    )


def test_router_sm90():
    _compile(
        gemma4_fused_ops._topk_softmax_scale_bwd_kernel, "*fp32 *i64 *bf16 *fp32 *bf16 *fp32 i32 i32 i32", E=128, K=8
    )


@pytest.mark.parametrize("k", [2816, 2112, 4096, 8192])
def test_dense_sm90(k):
    _compile(gemma4_dense._quantize_rows, "*bf16 *fp8e4nv *fp32", K=k, SM=k, SK=1, BLOCK=triton.next_power_of_2(k))


@pytest.mark.parametrize("mean", [True, False])
def test_softcap_sm90(mean):
    from liger_kernel.ops.cross_entropy import (  # noqa: PLC0415 - optional kernel backend
        liger_cross_entropy_kernel as ce,
    )

    values = {
        "BLOCK_SIZE": 32768,
        "label_smoothing": 0.0,
        "lse_square_scale": 0.0,
        "reduction": "mean" if mean else "sum",
        "weight_ptr": None,
        "z_loss_ptr": None,
        "predicted_tokens_ptr": None,
        "HAS_WEIGHT": False,
        "HAS_GRADIENTS": True,
        "HAS_SOFTCAPPING": True,
        "RETURN_TOKEN_ACCURACY": True,
        "RETURN_PREDICTED_TOKENS": False,
        "RETURN_Z_LOSS": False,
    }
    types = {
        "X_ptr": "*bf16",
        "Y_ptr": "*i64",
        "loss_ptr": "*fp32",
        "token_accuracy_ptr": "*fp32",
        "softcap": "fp32",
        "weight_sum": "fp32",
    }
    _compile(ce, " ".join(types.get(n, "i32") for n in ce.arg_names if n not in values), warps=32, **values)


@pytest.mark.parametrize("static", [True, False])
def test_native_dispatch_replayed_once(static):
    d = SimpleNamespace(num_experts=128, ep_size=8, spans_domains=False, _ensure_buffer=Mock(), _gemma_static_tokens=4)
    backend = d.backend = object.__new__(_LegacyBackend)
    backend._d = d
    buf = Mock()
    backend._arena = SimpleNamespace(buffer=buf)
    buf.get_dispatch_layout.return_value = (1, 2, 3, 4, None)
    x = torch.randn(4, 2816, dtype=torch.bfloat16)
    ids = torch.zeros((4, 8), dtype=torch.int64)
    rw = torch.rand(4, 8)
    pair = (torch.empty_like(x, dtype=torch.float8_e4m3fn), torch.ones(4, 22))
    buf.rank = 3
    prefix = torch.zeros((8, 8), dtype=torch.int32)
    prefix[-1, buf.rank] = 3
    handle = (prefix,)
    recv_ids = torch.ones((32 if static else 4, 8), dtype=ids.dtype)
    buf.dispatch.return_value = (pair, recv_ids, rw, [] if static else [128] * 16, handle, None)
    scope = RecomputeScope()
    with (
        patch.object(dispatcher, "deep_ep", return_value=SimpleNamespace(topk_idx_t=torch.int64)),
        patch.object(fp, "_quantize_rows") as quantizer,
    ):
        for _ in range(2):
            with scope:
                got = dispatcher.DeepEPDispatcher.dispatch_fp8(d, x, ids, rw, owner=d, static=static)
                assert got[0] is pair and got[3] is handle
        quantizer.__getitem__.assert_called_once_with((1, 22))
        launch = quantizer.__getitem__.return_value
        launch.assert_called_once()
    buf.dispatch.assert_called_once()
    call = buf.dispatch.call_args
    q, scales = call.args[0]
    assert q is launch.call_args.args[2] and scales is launch.call_args.args[3]
    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert scales.shape == (4, 22) and scales.dtype == torch.float32
    assert call.kwargs["expert_alignment"] == 128
    assert call.kwargs["num_worst_tokens"] == (32 if static else 0)
    if static:
        assert (recv_ids[:3] == 1).all() and (recv_ids[3:] == -1).all()
    else:
        assert (recv_ids == 1).all()


@pytest.mark.parametrize("scale", [False, True])
def test_gemma_norm_semantics(scale):
    norm = Gemma4RMSNorm(256, with_scale=scale)
    x = torch.randn(3, 256)
    if scale:
        assert torch.equal(norm.weight, torch.ones_like(norm.weight))
        norm.weight.data.uniform_(-1, 1)
    expected = torch.nn.functional.rms_norm(x, (256,), norm.weight if scale else None, norm.eps)
    torch.testing.assert_close(norm(x), expected)
    if scale:
        assert not torch.allclose(norm(x), torch.nn.functional.rms_norm(x, (256,), norm.weight + 1, norm.eps))


@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_quack_adapter(offset):
    assert fused_modules._quack_gemma_shape((1, 1024, 2816))
    assert fused_modules._quack_gemma_shape((2048, 2816))
    assert not fused_modules._quack_gemma_shape((1, 4096, 2816))
    assert not fused_modules._quack_gemma_shape((4, 1024, 2816))

    from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional kernel backend

    assert "weight_offset" in inspect.signature(rmsnorm).parameters
    x, w = torch.randn(3, 32), torch.randn(32)
    with patch("quack.rmsnorm.rmsnorm", return_value=x) as call:
        fused_modules._quack_norm(x, w, 1e-6, offset)
    call.assert_called_once_with(x, w, eps=1e-6, weight_offset=offset, out_dtype=x.dtype)


@pytest.mark.parametrize("size", [1024, 2048])
def test_graph_no_nested_capture(size):
    pool = DenseGraphPool()
    assert pool.for_shape((1, size, 2816)) is pool
    x = torch.ones(4, 4)
    with patch("torch.cuda.current_stream"), patch("torch.cuda.is_current_stream_capturing", return_value=True):
        assert pool.run(lambda a: a + 1, x).sum() == 32
    assert not pool._slots
    assert pool.for_shape((2, size, 2816)) is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint_admits_both_expert_passes(dtype, reentrant, monkeypatch):
    monkeypatch.setenv("HALO_OPT_GEMMA4_EXPERT_FP8", "1")
    weight = SimpleNamespace(dtype=dtype, requires_grad=True)
    layer = SimpleNamespace(
        training=True,
        ep_size=8,
        expert_tp_size=1,
        _use_grouped_mm=True,
        gate_up_proj=weight,
        down_proj=weight,
        dispatcher=SimpleNamespace(backend=SimpleNamespace(dispatch_backward_async=Mock())),
        _can_use_fused_packed_moe_tail=lambda x: True,
    )
    flat = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
    scope = RecomputeScope()
    for grad in (not reentrant, True):
        with scope, torch.set_grad_enabled(grad):
            assert EPGemma4MoELayer._use_backward_overlap(layer, flat, SimpleNamespace(requires_grad=grad))
    with torch.no_grad(), RecomputeScope():
        assert not EPGemma4MoELayer._use_backward_overlap(layer, flat, SimpleNamespace(requires_grad=False))


def _check_expert_autograd():
    """Execute the custom autograd node in the interpreter with a one-rank transport and CPU GEMMs."""

    def dense_mm(value, weight, ends, layout, backend, *, dgrad=False):
        assert backend == "deepgemm" and ends.tolist() == [128]
        if isinstance(value, tuple):
            bits, scales = value
            value = (bits.float() * scales).bfloat16()
        return value @ (weight[0].T if dgrad else weight[0])

    def dense_dw(ctx, x, dy, ends):
        return (x.T @ dy)[None]

    def send(x, ids, weights, **kwargs):
        return fp.dispatch_operand(x), ids, weights, None, (128,)

    event = Mock()
    transport = SimpleNamespace(
        combine_backward=lambda grad, handle: grad,
        dispatch_backward_async=lambda dx, dr, handle: (dx, dr, event),
    )
    owner = SimpleNamespace(
        dispatcher=SimpleNamespace(backend=transport, dispatch_fp8=send, combine=lambda x, *args, **kwargs: x),
        experts_per_rank=1,
        _require_recv_counts=lambda counts: counts,
        _fused_glu_mul=fused_glu.GluCombine.gelu_tanh(),
    )
    ids = torch.full((3, 8), -1, dtype=torch.int64)
    ids[:, 3] = 0
    x = torch.ones((3, 128), dtype=torch.bfloat16, requires_grad=True)
    weights = torch.full((3, 8), 0.5, requires_grad=True)
    eye = torch.eye(128, dtype=torch.bfloat16)
    up = torch.cat((eye, eye), 1)[None].requires_grad_()
    down = eye[None].clone().requires_grad_()
    activation = fused_glu._glu_forward(x.detach(), x.detach(), owner._fused_glu_mul)
    dg = torch.empty_like(activation)
    du = torch.empty_like(activation)
    fused_glu._glu_backward(x.detach(), x.detach(), torch.full_like(x, 0.5), dg, du, owner._fused_glu_mul)
    expected_dw = (x.detach().T @ torch.cat((dg, du), 1))[None]
    expected_down = (activation.T @ torch.full_like(x, 0.5))[None]
    dr = torch.zeros_like(weights)
    dr[:, 3] = activation.float().sum(1).bfloat16().float()
    expected = (dg + du, dr, expected_dw, expected_down)
    for discard in (True, False):
        with (
            patch.dict(os.environ, HALO_OPT_GEMMA4_EXPERT_FP8="1", HALO_OPT_GEMMA4_STATIC_EP="0"),
            patch.object(block, "expert_fp8_mm", dense_mm),
            patch.object(block, "_wgrad", dense_dw),
            patch.object(block, "expert_output_admission", return_value=(discard, None)),
        ):
            result = block.GemmaExpertBlock.apply(x, ids, weights, up, down, owner)
            torch.testing.assert_close(result, activation * 0.5, rtol=0, atol=0)
            for retain in (True, False):
                grads = torch.autograd.grad(result.sum(), (x, weights, up, down), retain_graph=retain)
                for actual, gold in zip(grads, expected, strict=True):
                    torch.testing.assert_close(actual, gold, rtol=0, atol=0)
    assert event.current_stream_wait.call_count == 4

    def send_bf16(x, ids, weights, **kwargs):
        return x, ids, weights, None, (3,)

    def grouped_mm(a, w, offs):
        assert offs.tolist() == [3]
        return a @ w[0]

    owner.dispatcher.dispatch = send_bf16
    for native in (True, False):
        for limit, reserved in ((1, 0), (1 << 30, 0), (1 << 30, 69 << 30)):
            owner._gemma_activation_budget = (limit, 70 << 30)
            with (
                patch.dict(os.environ, HALO_OPT_GEMMA4_EXPERT_FP8=str(int(native)), HALO_OPT_GEMMA4_STATIC_EP="0"),
                patch.object(block, "expert_fp8_mm", dense_mm),
                patch.object(block, "_wgrad", dense_dw),
                patch.object(block.F, "grouped_mm", grouped_mm),
                patch("torch.cuda.memory_allocated", return_value=0),
                patch("torch.cuda.memory_reserved", return_value=reserved),
            ):
                with torch.no_grad():
                    initial = block.GemmaExpertBlock.apply(x, ids, weights, up, down, owner, True)
                result = block.GemmaExpertBlock.apply(x, ids, weights, up, down, owner)
                torch.testing.assert_close(initial, result, rtol=0, atol=0)
                torch.testing.assert_close(result, activation * 0.5, rtol=0, atol=0)
                for retain in (True, False):
                    grads = torch.autograd.grad(result.sum(), (x, weights, up, down), retain_graph=retain)
                    for actual, gold in zip(grads, expected, strict=True):
                        torch.testing.assert_close(actual, gold, rtol=0, atol=0)
    assert event.current_stream_wait.call_count == 16


def _interpret():
    import liger_kernel.ops.cross_entropy as cross  # noqa: PLC0415 - optional kernel backend

    torch.manual_seed(19)
    x = torch.randint(-7, 8, (6, 2816)).bfloat16()
    x[:, ::128] = 7
    x[0].zero_()
    q, s = fp.dispatch_operand(x)
    assert s.shape == (6, 22) and s.is_contiguous() and q.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(q.float() * s.repeat_interleave(128, dim=1), x.float(), rtol=0, atol=0)
    ids = torch.full((6, 8), -1, dtype=torch.long)
    ids[0, 0] = 9
    ids[1, 0] = 0
    ids[1, 4] = 9
    ids[3, 7] = 9
    ids[5, 2] = 15
    w = torch.arange(48).view(6, 8).float() / 64
    counts = tuple(128 if i in (0, 9, 15) else 0 for i in range(16))
    for capacity in (None, 512):
        idx, sw, groups, ends, inverse, _ = moe_route_sort.route_slots(
            ids, w, 16, counts, alignment=128, capacity=capacity
        )
        assert ends.tolist() == torch.tensor(counts).cumsum(0).tolist()
        valid = idx >= 0
        assert idx[valid].tolist() == [8, 0, 12, 31, 42]
        assert torch.equal(sw[valid], w.flatten()[idx[valid]].bfloat16())
        assert not sw[~valid].count_nonzero()
        assert sorted(inverse[inverse < len(idx)].tolist()) == [0, 128, 129, 130, 256]
        (qx, sx), layout = fp.pack_received((q, s), idx, groups)
        assert sx.stride() == (1, len(idx))
        assert layout.groups[valid].tolist() == [0, 9, 9, 9, 15]
        assert torch.equal(qx.view(torch.uint8)[valid], q.view(torch.uint8)[idx[valid] // 8])
        assert not qx.view(torch.uint8)[~valid].count_nonzero()
    # Use a small set of private packed buffers for elementwise checks.
    slots = torch.tensor([8, -1, 12, 31])
    weights = torch.tensor([0.25, 0.0, 0.5, 0.125], dtype=torch.bfloat16)
    grad = torch.ones((6, 128), dtype=torch.bfloat16)
    y = torch.full((4, 128), 2.0, dtype=torch.bfloat16)
    de, dr = moe_permute.packed_route_grads(grad, y, weights, slots)
    assert torch.equal(de, weights[:, None].expand_as(de))
    ref = torch.zeros_like(dr)
    ref.flatten()[[8, 12, 31]] = 256
    assert torch.equal(ref, dr)
    # Missing NVRTC, odd widths and a misaligned input must all leave Triton's two buffers distinct.
    for width, offset, module in ((128, 0, None), (7, 0, object()), (1025, 0, object()), (128, 1, object())):
        grad = torch.ones((6, width), dtype=torch.bfloat16)
        y = torch.full((4 * width + offset,), 2.0, dtype=grad.dtype)[offset:].view(4, width).detach()
        with patch("halo.kernels.cuda_nvrtc.experts.warmed", return_value=module):
            expected = moe_permute.packed_route_grads(grad, y, weights, slots)
            actual = moe_permute.packed_route_grads(grad, y, weights, slots, reuse_output=True)
        assert actual[0].data_ptr() != y.data_ptr() and (y == 2).all()
        for got, want in zip(actual, expected, strict=True):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
        assert torch.equal(actual[0], weights[:, None].expand_as(y))
        assert (actual[1].flatten()[slots[slots >= 0]] == torch.tensor(2 * width).bfloat16()).all()
    small = torch.ones((128, 128), dtype=torch.bfloat16)
    rec = fp.restore_rows(*fp.dispatch_operand(small))
    assert torch.equal(rec, small)

    def tanh(x):
        return 2 * tl.sigmoid(2 * x) - 1

    with (
        patch.object(fused_glu, "tanh", tanh),
        patch.object(fused_glu, "_GELU_SQRT_2_OVER_PI", 0.7978845608028654),
        patch.object(fused_glu, "_GELU_TANH_COEFF", 0.044715),
    ):
        _check_expert_autograd()
        gu = torch.randn(128, 1408, dtype=torch.bfloat16)
        halves = gu.chunk(2, dim=1)
        act = fused_glu._glu_forward(*halves, fused_glu.GluCombine.gelu_tanh())
        original = gu.clone()
        storage = (torch.zeros(128, 2816, dtype=torch.float8_e4m3fn), torch.ones(22, 128).T)
        reused = fp.packed_geglu_fp8(gu, scratch=storage)
        assert all(a.data_ptr() == b.data_ptr() for a, b in zip(reused, storage, strict=True))
        assert torch.equal(gu, original)
        operand = fp.packed_geglu_fp8(gu, inplace=True)
        assert torch.equal(gu[:, :704], act) and torch.equal(gu[:, 704:], original[:, 704:])
        assert not operand[0].view(torch.uint8)[:, 704:].count_nonzero()
        reference = fp._row_operand(act, fp.ExpertRowLayout(None, None, torch.zeros(128, dtype=torch.int32)))
        assert torch.equal(operand[0].view(torch.uint8), reference[0].view(torch.uint8))
        assert torch.equal(operand[1], reference[1])
        assert torch.equal(reused[0].view(torch.uint8), reference[0].view(torch.uint8))
        assert torch.equal(reused[1], reference[1])
        dy = torch.ones_like(act)
        separate = torch.empty_like(original)
        args = fused_glu.GluCombine.gelu_tanh()
        fused_glu._glu_backward(*original.chunk(2, dim=1), dy, *separate.chunk(2, dim=1), args)
        fused_glu._glu_backward(*original.chunk(2, dim=1), dy, *original.chunk(2, dim=1), args)
        assert torch.equal(original, separate)
    with patch.object(cross, "tanh", tanh):
        a = torch.randn(5, 32, requires_grad=True)
        b = torch.randn(128, 32, requires_grad=True)
        labels = torch.tensor([0, 19, 33, 47, 127])
        loss, _ = CompactLinearCE.apply(a, b, labels, 30, 4, True, True, False)
        gold = torch.nn.functional.cross_entropy(30 * ((a @ b.T) / 30).tanh(), labels)
        torch.testing.assert_close(loss, gold, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            torch.autograd.grad(loss, (a, b)), torch.autograd.grad(gold, (a, b)), rtol=1e-4, atol=1e-5
        )


def test_interpreted_gemma():
    subprocess.run(
        [sys.executable, "-c", "from tests.cpu.kernels.test_gemma4_packed import _interpret; _interpret()"],
        env=dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES=""),
        check=True,
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
