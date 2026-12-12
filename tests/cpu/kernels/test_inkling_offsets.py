"""Check the 32K Mini address ranges and compile the corresponding launches without a GPU."""

import inspect
import re

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import (
    halo_fp8_frozen_moe,
    inkling_gate_norm,
    inkling_loop_lora,
    inkling_mini,
    inkling_norm,
    inkling_residual,
    inkling_sink_attention,
    inkling_w7,
)
from tests.common.repo import probe_findings


@pytest.mark.parametrize(("batch", "length"), [(5, 4096), (1, 32768)])
def test_message_ranges_cover_storage_once(batch, length):
    # Each of the 48 vectors owns a contiguous interval. Check both ends of
    # every interval using the actual strides after unbinding the 12 readers.
    messages = torch.empty(batch, length, 48, 2304, device="meta", dtype=torch.bfloat16)
    readers = messages.unflatten(-2, (12, 4)).unbind(-3)
    rows = torch.arange(batch * length, dtype=torch.int64)
    first = []
    for reader in readers:
        for view in reader.unbind(-2):
            flat = view.reshape(-1, 2304)
            assert flat.stride() == (48 * 2304, 1)
            first.append(flat.storage_offset() + rows * flat.stride(0))
    starts = torch.stack(first, dim=1).flatten()
    assert starts[0] == 0
    assert torch.all(starts.diff() == 2304)
    assert starts[-1] + 2303 == messages.numel() - 1
    assert starts[-1].int() < 0  # Negative control for signed 32-bit token-stride arithmetic.


def test_strided_pack_in_interpreter():
    # The interpreter models BF16 dot inputs as integers. Use exactly representable
    # FP32 operands and inspect the scaled values just before the FP8 store.
    probe = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.halo_fp8_frozen_moe import _pack_channels


torch.set_num_threads(1)
torch.manual_seed(442)
weight = torch.randn(3, 23, 59)
weight[:, 17] = 0
for w in (weight, weight.mT.contiguous().mT):
    dst = torch.empty(w.shape)
    scales = torch.empty(3, 23)
    _pack_channels[(3 * 6,)](w, dst, scales, *w.stride(), 23, 59, 64, 4, enable_fp_fusion=False)
    peak = w.abs().amax(-1)
    expected = torch.where(peak == 0, 1, peak / 448)
    assert torch.equal(scales, expected)
    assert torch.equal(dst, w * expected.reciprocal().unsqueeze(-1))

print("TILES:")
"""
    assert not probe_findings(probe, "TILES:")


class _Offline:
    """Compile from the launcher's real strides and constants, with meta tensors for pointer types."""

    def __init__(self, kernel):
        self.kernel = kernel
        self.compiled = False

    def __getitem__(self, grid):
        assert 0 < grid[0] < 2**31 and all(0 < n < 2**16 for n in grid[1:])
        return self.compile

    def compile(self, *args, **options):
        fn = self.kernel
        bound = inspect.signature(fn.fn).bind(*args)
        bound.apply_defaults()
        types = {
            torch.int32: "*i32",
            torch.int64: "*i64",
            torch.float32: "*fp32",
            torch.bfloat16: "*bf16",
            torch.float8_e4m3fn: "*fp8e4nv",
        }
        constants, signature = {}, {}
        for index, (name, value) in enumerate(bound.arguments.items()):
            if index in fn.constexprs:
                signature[name] = "constexpr"
                constants[name] = value
            else:
                signature[name] = types[value.dtype] if isinstance(value, torch.Tensor) else "i32"
        source = ASTSource(fn=fn, signature=signature, constexprs=constants)
        asm = triton.compile(source, target=GPUTarget("cuda", 90, 32), options=options).asm
        assert asm["cubin"]
        # The launch index must widen before multiplying by a token stride.
        axis = "z" if fn.__module__ == inkling_sink_attention.__name__ else "x"
        pid = re.search(rf"(%\w+) = tt\.get_program_id {axis} : i32", asm["ttir"])
        assert pid and f"arith.extsi {pid[1]} : i32 to i64" in asm["ttir"], fn.__name__
        self.compiled = True


@pytest.fixture
def offline(monkeypatch):
    launches = []

    def install(module, *names):
        for name in names:
            kernel = _Offline(getattr(module, name))
            monkeypatch.setattr(module, name, kernel)
            launches.append(kernel)

    yield install
    assert launches and all(kernel.compiled for kernel in launches)


def _meta(*shape, dtype=torch.bfloat16, grad=True):
    return torch.empty(*shape, dtype=dtype, device="meta", requires_grad=grad)


@pytest.mark.parametrize("tiled", [True, False])
def test_message_addressing_sm90(offline, monkeypatch, tiled):
    monkeypatch.setattr(inkling_mini.options, "w13_residual_tiled", tiled)
    if tiled:
        offline(inkling_residual, "_residual_scores", "_residual_values", "_bank_vjp")
    else:
        offline(inkling_residual, "_read", "_read_vjp")
    k = 5 if tiled else 1
    block = _meta(32768, k, 2304, dtype=torch.float32)
    hidden = _meta(32768, 2304, dtype=torch.float32)
    query = _meta(48, 2304, dtype=torch.float32, grad=False)
    out = inkling_residual._ResidualRead.apply(block, hidden, query, 1e-6, None, None, True)
    assert out.numel() == 3_623_878_656
    out.backward(torch.empty_like(out))


def test_strided_gate_addressing_sm90(offline):
    offline(inkling_norm, "_rms_rows")
    offline(inkling_w7, "_gate_pair", "_gate_separate")
    hidden = _meta(32768, 2304, dtype=torch.float32)
    message = _meta(32768, 48, 2304, dtype=torch.float32)[:, -1]
    pair = inkling_norm.InklingRMS.apply(hidden, message, None, 1e-6, torch.bfloat16)
    z = pair @ _meta(4608, 64, grad=False)
    weights = [_meta(2304, 64, grad=False) for _ in range(2)]
    out = inkling_w7.GatePair.apply(hidden, message, z, *weights, True)
    out.backward(torch.empty_like(out))


def test_gate_norm_addressing_sm90(offline):
    offline(inkling_gate_norm, "_mix_rms")
    offline(inkling_gate_norm, "_gate_pair")
    hidden = _meta(32768, 2304, dtype=torch.float32)
    message = _meta(32768, 48, 2304, dtype=torch.float32)[:, -1]
    weights = [_meta(2304, 64, grad=False) for _ in range(2)]
    weight = _meta(2304, grad=False)
    out = inkling_gate_norm.GatedRMS.apply(hidden, message, _meta(32768, 64), *weights, weight, 1e-6)
    out.backward(torch.empty_like(out))


def test_long_sink_addressing_sm90(offline, monkeypatch):
    offline(inkling_sink_attention, "_forward", "_dq", "_dkv")
    monkeypatch.setattr(inkling_mini.options, "w7_attn_tile", True)
    s = 32768
    q, k, v = (_meta(1, s, h, 128).transpose(1, 2) for h in (24, 8, 8))
    bias = _meta(1, s, 24, 1024).transpose(1, 2)
    sink = _meta(1, 24, s, 1, dtype=torch.float32)
    first, valid = (_meta(1, s, dtype=torch.int32, grad=False) for _ in range(2))
    out = inkling_sink_attention.sink_attention(q, k, v, bias, sink, first, valid, 128**-0.5, None)
    out.backward(torch.empty_like(out))


@pytest.mark.parametrize("width", [1152, 2304])
@pytest.mark.parametrize("transposed", [False, True])
def test_expert_bank_sm90(offline, width, transposed):
    offline(halo_fp8_frozen_moe, "_pack_channels")
    weight = _meta(128, width, 2304, grad=False)
    if transposed:
        weight = weight.mT.contiguous().mT
    codes, scale = halo_fp8_frozen_moe.pack_channels(weight.mT)
    assert codes.shape == weight.shape and codes.mT.is_contiguous()
    assert scale.shape == (128, 2304)


def test_routed_fp8_sm90(offline):
    offline(halo_fp8_frozen_moe, "_scatter_codes", "_quant_gate_grad")
    s, d = 32768, 2304
    rows = s * 8
    ids = _meta(s, 8, dtype=torch.int32, grad=False)
    q = _meta(rows, d, dtype=torch.float8_e4m3fn, grad=False)
    scales = _meta(rows, dtype=torch.float32, grad=False)
    halo_fp8_frozen_moe._scatter_codes[(s,)](
        _meta(s, d), ids, q, scales, d, 8, 4096, num_warps=4, enable_fp_fusion=False
    )
    codes, grad_scales = halo_fp8_frozen_moe.quantize_gate_grad(
        _meta(rows, d),
        _meta(rows, d // 2),
        (7.0, 8.0),
        _meta(128, d, dtype=torch.float32),
        _meta(128, dtype=torch.int32, grad=False),
        ids.flatten(),
    )
    assert codes.shape == q.shape and grad_scales.shape == scales.shape


@pytest.mark.parametrize("transpose", [False, True])
def test_loop_weights_sm90(offline, transpose):
    offline(inkling_loop_lora, "_three_grad")
    tokens, width = 32768, 2304
    pair = (_meta(tokens, 16), _meta(tokens, width))
    out = _meta(width, 16) if transpose else _meta(16, width)
    inkling_loop_lora._three_grad[(triton.cdiv(width, 16),)](
        *pair, *pair, *pair, out, tokens, width, transpose, 16, num_warps=1, enable_fp_fusion=False
    )


def test_position_scale_sm90(offline):
    offline(inkling_w7, "_head_clip")
    x = _meta(1, 32768, 24, 128)
    weight = _meta(24, 128, grad=False)
    scale = _meta(1, 32768, dtype=torch.float32, grad=False)
    y = inkling_w7.HeadClip.apply(x, weight, scale, 4.0)
    y.backward(torch.empty_like(y))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
