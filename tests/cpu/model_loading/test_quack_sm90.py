"""Offline compilation of Quack's Qwen norm and cross-entropy row kernels."""

import os
import re
import subprocess
import sys

import pytest


def test_quack_sm90a_cubins(tmp_path):
    # CuTe reads its architecture when imported. Use an isolated compiler process and a cold cache.
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "CUTE_DSL_ARCH": "sm_90a",
        "CUTE_DSL_KEEP_CUBIN": "1",
        "CUTE_DSL_KEEP_PTX": "1",
        "QUACK_CACHE_DIR": str(tmp_path / "cache"),
        "TMPDIR": str(tmp_path),
    }
    program = """
import importlib
import cutlass

rms = importlib.import_module("quack.rmsnorm")
ce = importlib.import_module("quack.cross_entropy")
bf = cutlass.BFloat16
for width in (256, 2048):
    for weight in (bf, cutlass.Float32):
        for store_rstd in (True, False):
            rms._compile_rmsnorm_fwd(
                bf, bf, None, weight, None, None, width, store_rstd, False, False, False, 1.0,
            )
        rms._compile_rmsnorm_bwd(width, bf, bf, bf, weight, False, None, None, True, weight_offset=1.0)
for train in (True, False):
    ce.CrossEntropy.compile(bf, cutlass.Int64, None, 248320, False, train, None, None)
"""
    subprocess.run([sys.executable, "-c", program], cwd=tmp_path, env=env, check=True)
    cubins = sorted(tmp_path.glob("*quack*.sm_90a.cubin"))
    assert len(cubins) == 14
    for cubin in cubins:
        assert ".target sm_90a" in cubin.with_suffix(".ptx").read_text()
        result = subprocess.run(
            ["cuobjdump", "-res-usage", "-sass", str(cubin)],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        stats = re.findall(r"REG:(\d+) STACK:(\d+) SHARED:\d+ LOCAL:(\d+)", result.stdout)
        assert stats and all(stack == local == "0" for _, stack, local in stats), (cubin, stats)
        assert "Function :" in result.stdout and not re.search(r"\b(?:STL|LDL)\b", result.stdout), cubin
        print(cubin.name, stats)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
