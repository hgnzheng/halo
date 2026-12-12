"""CPU checks and offline Hopper assembly for Qwen's rectangular training paths."""

import os
import subprocess
import sys
from collections import Counter
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace

import pytest
import torch
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.deepep.backends import _ElasticBackend
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.entrypoints.qwen35_execution import resolve_qwen35_execution
from halo.kernels import fp8_expert as fp8
from halo.kernels import qwen35_replay_graph as graphs
from halo.kernels.gdn_conv import (
    chunk_norm_kernel,
    conv_qkv_kernel,
    supports_conv_qkv,
)
from halo.kernels.moe_chunk_merge import join_chunks_kernel
from halo.kernels.moe_route_weights import route_weight_kernel
from tests.cpu.kernels.test_gdn_chunk import assemble


@pytest.mark.parametrize("weight", ["*bf16", "*fp32", "constexpr"])
def test_sm90_conv(weight, tmp_path):
    assemble(conv_qkv_kernel, ["*bf16", weight] + ["*bf16"] * 4 + ["*fp32"] * 2 + ["*bf16", "i32"], {}, 4, tmp_path)


@pytest.mark.parametrize("backward,padded", [(False, False), (True, False), (False, True)])
def test_sm90_route(backward, padded, tmp_path):
    types = [
        "*fp32",
        "*i32",
        "*i64" if padded else "constexpr",
        "*fp32" if backward else "*bf16",
        "i32",
        "i32",
        "constexpr",
        "constexpr",
    ]
    assemble(route_weight_kernel, types, {"BACKWARD": backward, "PADDED": padded}, 4, tmp_path)


@pytest.mark.parametrize("accuracy", [False, True])
@pytest.mark.parametrize("mean", [False, True])
def test_sm90_compact(accuracy, mean):
    constants = {
        "weight_ptr": None,
        "z_loss_ptr": None,
        "predicted_tokens_ptr": None,
        "softcap": None,
        "lse_square_scale": 0.0,
        "label_smoothing": 0.0,
        "reduction": "mean" if mean else "sum",
        "RETURN_Z_LOSS": False,
        "RETURN_TOKEN_ACCURACY": accuracy,
        "RETURN_PREDICTED_TOKENS": False,
        "BLOCK_SIZE": 32768,
        "HAS_WEIGHT": False,
        "HAS_SOFTCAPPING": False,
        "HAS_GRADIENTS": True,
    }
    if not accuracy:
        constants["token_accuracy_ptr"] = None
    types = {
        "X_ptr": "*bf16",
        "Y_ptr": "*i64",
        "loss_ptr": "*fp32",
        "token_accuracy_ptr": "*fp32",
        "weight_sum": "fp32",
    }
    signature = {
        name: "constexpr" if name in constants else types.get(name, "i32")
        for name in liger_cross_entropy_kernel.arg_names
    }
    code = triton.compile(
        ASTSource(liger_cross_entropy_kernel, signature, constants),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": 32},
    )
    assert code.asm["cubin"] and ".target sm_90" in code.asm["ptx"]


def test_pipeline_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-m", "tests.cpu.kernels.qwen35_pipeline"], env=env, check=True)


@pytest.mark.parametrize("length,batch", [(1024, 1), (2048, 1), (4096, 1), (1024, 7), (2048, 3)])
def test_policy(length, batch, monkeypatch):
    flags = resolve_qwen35_execution(length, batch)
    assert flags["HALO_OPT_HF_TWO_CHUNK_EP"] == (batch > 1)
    assert flags["HALO_OPT_HF_LAYER_STATES"] and flags["HALO_OPT_HF_SEGMENTS"]
    assert flags["HALO_OPT_HF_CONV_QKV"]
    assert flags["HALO_OPT_HF_PACK_BETA"] and flags["HALO_OPT_HF_ROUTE_WEIGHTS"]
    assert flags["HALO_OPT_HF_COMPACT_LOSS"] and flags["HALO_OPT_HF_PRICE_MASTER"]
    assert not flags["HALO_OPT_HF_FP8_MOE"]
    monkeypatch.setenv("HALO_OPT_HF_FP8_MOE", "1")
    monkeypatch.setenv("HALO_OPT_HF_FP8_DISPATCH", "1")
    assert not resolve_qwen35_execution(length, batch)["HALO_OPT_HF_TWO_CHUNK_EP"]


def test_cache_limit_and_version(monkeypatch):
    banks = fp8._PackedBanks(128 * 128 + 4)
    monkeypatch.setattr(fp8, "_weights", banks)

    def pack(t):
        return t.detach().to(torch.float8_e4m3fn).contiguous(), torch.ones(1, 1, 1)

    monkeypatch.setattr(fp8, "cast_weight_blocks_to_fp8", pack)
    a, b = [torch.nn.Parameter(torch.randn(1, 128, 128)) for _ in range(2)]
    first = fp8._weight_operand(a, False)
    other = fp8._weight_operand(b, False)
    assert first is fp8._weight_operand(a, False) and other is not fp8._weight_operand(b, False)
    assert len(banks) == 1
    with torch.no_grad():
        a.add_(1)
    assert fp8._weight_operand(a, False) is not first
    assert len(banks) == 1
    fp8.clear_fp8_banks()
    assert not len(banks)


def test_stacked_states_restore_and_repeat(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(wait_event=lambda event: None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    xs = (torch.empty(4), torch.empty(4))
    temp = torch.empty_like(xs[0])
    saves = graphs._SavedBuffers(xs)
    for operand in (*xs, temp[1:], temp):
        saves.pack(operand)
    assert len(saves.buffers) == 1
    pair = SimpleNamespace(
        xs=xs,
        state=tuple(saves.buffers.values()),
        ys=(torch.empty(4),),
        dys=(torch.empty(4),),
        dxs=(torch.empty(4), torch.empty(4)),
        lease=None,
        retained=set(),
        finished=SimpleNamespace(record=lambda: None),
    )
    cache = SimpleNamespace(lock=Lock(), stats=Counter())

    def produce():
        temp.copy_(xs[0] * xs[1])
        pair.ys[0].copy_(temp.square())

    def consume():
        for out, other in zip(pair.dxs, reversed(xs), strict=True):
            out.copy_(pair.dys[0] * 2 * temp * other)
        temp.fill_(float("nan"))

    pair.forward_graph = SimpleNamespace(replay=produce)
    pair.backward = SimpleNamespace(replay=consume)
    leaves = [torch.linspace(0.1, 0.8, 4, requires_grad=True) for _ in range(5)]
    actual = expected = leaves[0]
    for weight in leaves[1:]:
        (actual,) = graphs._Retained.apply(pair, cache, actual, weight)
        expected = (expected * weight).square()
    assert torch.equal(actual, expected)
    want = torch.autograd.grad(expected.sum(), leaves)
    for retain in (True, False):
        got = torch.autograd.grad(actual.sum(), leaves, retain_graph=retain)
        for g, w in zip(got, want, strict=True):
            assert torch.equal(g, w)
    assert cache.stats["retained_forward"] == 4 and cache.stats["retained_backward"] == 8


@pytest.mark.parametrize("weight", ["*bf16", "*fp32"])
@pytest.mark.parametrize("sm", [90, 100, 103, 120])
def test_chunk_norm_compilation(weight, sm):
    sig = ["*bf16"] * 4 + ["*fp32", "*bf16", weight, "*bf16", "*fp32", "*bf16", "fp32", "fp32", "constexpr"]
    source = ASTSource(
        chunk_norm_kernel,
        dict(zip(chunk_norm_kernel.arg_names, sig, strict=True)),
        {"SPLIT_ROWS": sm == 120},
        attrs={(i,): [["tt.divisibility", 16]] for i in range(10)},
    )
    code = triton.compile(
        source, target=GPUTarget("cuda", sm, 32), options={"num_warps": 8, "num_stages": 1, "enable_fp_fusion": False}
    )
    assert f".target sm_{sm}" in code.asm["ptx"] and code.asm["cubin"]


def test_chunk_norm_interpreter():
    env = {**os.environ, "TRITON_INTERPRET": "1", "CUDA_VISIBLE_DEVICES": ""}
    subprocess.run([sys.executable, "-m", "tests.cpu.kernels.qwen35_pipeline", "chunk"], env=env, check=True)


def test_static_dispatch_bound(monkeypatch):
    monkeypatch.setattr(capacity_scope, "fixed_tokens", 7168)
    backend = SimpleNamespace(_d=None)
    for tokens in (1, 3584, 7168):
        assert _ElasticBackend._resolve_capacity(backend, tokens, 8) == 7168
    with pytest.raises(RuntimeError, match="bound"):
        _ElasticBackend._resolve_capacity(backend, 7169, 8)


def test_snapshot_groups_by_dtype():
    original = (torch.randn(5), torch.randn(6).bfloat16(), torch.randn(7))
    copies = graphs._snapshot(original)
    assert copies[0].untyped_storage().data_ptr() == copies[2].untyped_storage().data_ptr()
    for a, b in zip(original, copies, strict=True):
        assert torch.equal(a, b) and a.data_ptr() != b.data_ptr()


def test_reject_float_conv_weights(monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_CONV_QKV", "1")
    x = SimpleNamespace(is_cuda=True, is_contiguous=lambda: True, dtype=torch.bfloat16)
    w = torch.ones(8192, 1, 4)
    assert not supports_conv_qkv(x, x, SimpleNamespace(conv1d=SimpleNamespace(weight=w)), {})


@pytest.mark.parametrize("ids", ["*i32", "*i64", None])
def test_sm90_merge(ids):
    types = ["*bf16"] * 3 + ["*i64", "i32"]
    types += [ids] * 3 + ["*fp32"] * 3 + ["*i32"] * 2 + ["*i64"] if ids else ["constexpr"] * 9
    types += ["i32", "constexpr"]
    constants = {"META": ids is not None}
    if not ids:
        constants.update(dict.fromkeys(join_chunks_kernel.arg_names[5:14]))
    source = ASTSource(join_chunks_kernel, dict(zip(join_chunks_kernel.arg_names, types, strict=True)), constants)
    code = triton.compile(source, target=GPUTarget("cuda", 90, 32), options={"num_warps": 4})
    assert ".target sm_90" in code.asm["ptx"] and code.asm["cubin"]


@pytest.mark.parametrize("sm", [90, 100, 103, 120])
def test_conv_activation_assembly(sm):
    types = ["*bf16"] * 6 + ["*fp32"] * 2 + ["*bf16", "i32"]
    source = ASTSource(conv_qkv_kernel, dict(zip(conv_qkv_kernel.arg_names, types, strict=True)), {})
    code = triton.compile(source, target=GPUTarget("cuda", sm, 32), options={"num_warps": 4})
    ptx = code.asm["ptx"]
    assert "ex2.approx" in ptx and "fma.rn" in ptx and "div.rn" not in ptx
    assert code.asm["cubin"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
