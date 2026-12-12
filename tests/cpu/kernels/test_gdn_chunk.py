"""Offline Hopper assembly checks and CPU execution of Qwen's FLA fusion."""

import os
import re
import subprocess
import sys

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.gdn_chunk import (
    GdnQkv,
    gdn_gate_grad_kernel,
    gdn_qkv_kernel,
    gdn_rectangular_backward,
    rectangular_layout,
    supports_gdn_qkv,
)


def assemble(kernel, types, constants, warps, folder):
    signature = dict(zip(kernel.arg_names, types, strict=True))
    constants = {name: constants.get(name) for name, t in signature.items() if t == "constexpr"}
    program = triton.compile(
        ASTSource(
            kernel,
            signature,
            constants,
            attrs={(i,): [["tt.divisibility", 16]] for i, t in enumerate(types) if t.startswith("*")},
        ),
        target=GPUTarget("cuda", 90, 32),
        options={
            "num_warps": warps,
            **({"num_stages": 1, "enable_fp_fusion": False} if kernel is gdn_rectangular_backward else {}),
        },
    )
    ptx = program.asm["ptx"]
    assert "wgmma" not in ptx.lower()
    assert ".target sm_90" in ptx and program.asm["cubin"]
    path = folder / f"{kernel.__name__}.ptx"
    path.write_text(ptx)
    # The system ptxas and the assembler bundled with Triton can allocate different registers.
    binary = path.with_suffix(".native.cubin")
    binary.write_bytes(program.asm["cubin"])
    native = subprocess.check_output(["cuobjdump", "-res-usage", "-sass", str(binary)], text=True)
    stats = re.findall(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", native)
    print("Triton registers, stack, local", stats)
    assert stats and all(s == local == "0" for _, s, local in stats)
    assert not re.search(r"\b(?:STL|LDL)\b", native)
    result = subprocess.run(
        ["ptxas", "-v", "-arch=sm_90a", str(path), "-o", str(path.with_suffix(".cubin"))],
        text=True,
        capture_output=True,
        check=True,
    )
    print(result.stderr)
    assert re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", result.stderr) == [("0", "0")]


@pytest.mark.parametrize("backward", [False, True])
def test_sm90_qkv(backward, tmp_path):
    types = ["*bf16"] * 4 + ["*fp32"] * 2 + ["*bf16"] * 3 + ["constexpr"]
    for i in (3,) if backward else (6, 7, 8):
        types[i] = "constexpr"
    assemble(gdn_qkv_kernel, types, {"BACKWARD": backward}, 4, tmp_path)


@pytest.mark.parametrize("log", ["*fp32", "*bf16"])
@pytest.mark.parametrize("bias", ["*fp32", "*bf16"])
def test_sm90_gate(log, bias, tmp_path):
    assemble(gdn_gate_grad_kernel, ["*fp32", "*fp32", "*bf16", log, bias, "*bf16", "*fp32"], {}, 1, tmp_path)


def test_sm90_tiled(tmp_path):
    types = ["*bf16"] * 7 + ["*fp32"] + ["*bf16"] * 3 + ["*fp32", "i32", "constexpr", "constexpr"]
    assemble(gdn_rectangular_backward, types, {"BK": 16, "BV": 32}, 2, tmp_path)


def test_rectangular_layout():
    q = torch.empty(2, 64, 16, 128, dtype=torch.bfloat16)
    v = torch.empty(2, 64, 32, 128, dtype=torch.bfloat16)
    h = torch.empty(2, 1, 32, 128, 128, dtype=torch.bfloat16)
    g = torch.empty(2, 64, 32)
    args = (q, q, v, v, h, h, v, g, v, 128**-0.5, False, None, 64, None)
    assert rectangular_layout(*args)
    for index, value in enumerate(
        (
            q[:, 1:],
            q.float(),
            v.float(),
            v.transpose(0, 1),
            h[:, 0],
            h.float(),
            None,
            g.bfloat16(),
            None,
            1.0,
            True,
            torch.arange(3),
            32,
            torch.zeros(1),
        )
    ):
        bad = list(args)
        bad[index] = value
        assert not rectangular_layout(*bad)


def test_ineligible_layout(monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_GDN_FUSION", "1")
    assert not supports_gdn_qkv(torch.ones(1, 1, 8192), None)
    with pytest.raises(ValueError):
        GdnQkv.apply(torch.empty(1, 8192, 2).transpose(1, 2))
    with pytest.raises(ValueError):
        GdnQkv.apply(torch.empty(1, 1, 4096))


def test_stock_fla_parity():
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TRITON_INTERPRET": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "HALO_OPT_GDN_RECOMPUTE_HANDOFF": "1",
    }
    subprocess.run([sys.executable, "-m", "tests.cpu.kernels.gdn_interpreter"], env=env, check=True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
