"""CPU reference operators for the SM90 ABI, checkpoint VJP and offline PTX assembly."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.distributed.expert_parallel.moe_layer import backward_overlap as overlap
from halo.kernels import fp8_expert as fp8
from halo.kernels.lowp import deepgemm_cast_triton as casts
from halo.models.expert_gate_checkpointing import (
    checkpointed_gate_caps,
    gate_retention_caps,
    retain_gate_up,
    take_gate_up,
)
from halo.models.gradient_checkpointing import RecomputeScope


def _tile_quant(blocks, axes, floor):
    amax = blocks.abs().amax(dim=axes, keepdim=True).clamp_min(floor)
    scale = (amax / 448).log2().ceil().clamp(-126, 127).exp2()
    return (blocks / scale).to(torch.float8_e4m3fn), scale


def _weight_cast(w):
    e, n, k = w.shape
    q, scale = _tile_quant(w.float().reshape(e, n // 128, 128, k // 128, 128), (2, 4), 1e-4)
    return q.reshape_as(w).contiguous(), scale.squeeze(4).squeeze(2).contiguous()


def _row_cast(x, src, width, floor):
    padded = F.pad(x.float(), (0, 0, 0, 1))[src.long()]
    q, scale = _tile_quant(padded.reshape(len(src), width // 128, 128), (2,), floor)
    return q.reshape_as(padded), scale.squeeze(2)


def _weight_value(op):
    q, s = op
    return q.float() * s.repeat_interleave(128, 1).repeat_interleave(128, 2)


class _CPUDeepGEMM:
    @staticmethod
    def get_m_alignment_for_contiguous_layout():
        return 128

    @staticmethod
    def get_mn_major_tma_aligned_tensor(s):
        return s.T.contiguous().T

    @staticmethod
    def m_grouped_fp8_gemm_nt_contiguous(a, b, out, groups):
        q, s = a
        assert q.dtype == b[0].dtype == torch.float8_e4m3fn
        assert s.dtype == b[1].dtype == torch.float32
        assert s.stride(0) == 1 or s.shape[-1] == 1
        assert b[0].is_contiguous() and b[1].is_contiguous()
        x = q.float() * s.repeat_interleave(128, 1)
        rhs = _weight_value(b)
        for i, weight in enumerate(rhs):
            live = groups == i
            if live.any():
                out[live] = (x[live] @ weight.T).to(out.dtype)


def _grouped_mm(x, w, *, offs):
    starts = [0, *offs.tolist()[:-1]]
    if w.ndim == 3:
        return torch.cat([x[a:b] @ bank for a, b, bank in zip(starts, offs.tolist(), w, strict=True)])
    return torch.stack([x[:, a:b] @ w[a:b] for a, b in zip(starts, offs.tolist(), strict=True)])


@pytest.mark.parametrize("ends", [[0, 1, 129, 129], [1, 2, 3, 4], [0, 0, 0, 0], [129, 256, 256, 259]])
def test_padded_row_layout(ends):
    offs = torch.tensor(ends, dtype=torch.int32)
    dst, src, groups = fp8._row_layout(offs, ends[-1], 128)
    assert src.numel() % 128 == 0
    assert src[dst].tolist() == list(range(ends[-1]))
    assert (groups[src == -1] == -1).all()
    assert dst.unique().numel() == len(dst)
    for i, (a, b) in enumerate(zip([0, *ends[:-1]], ends, strict=True)):
        assert groups[dst[a:b]].tolist() == [i] * (b - a)
        if b > a:
            assert dst[a].item() % 128 == 0


def test_host_counts_size_exact_aligned_segments():
    offsets = torch.tensor([1, 1, 129, 257], dtype=torch.int32)
    offsets._halo_host_expert_counts = (1, 0, 128, 128)
    dst, src, groups = fp8._row_layout(offsets, 257, 128)
    assert len(src) == 3 * 128
    assert groups[dst[1:129]].tolist() == [2] * 128
    assert fp8._row_layout(offsets, 257, 128)[0] is dst
    offsets[-1] += 1
    with pytest.raises(RuntimeError, match="padded extent"):
        fp8._row_layout(offsets, 258, 128)


def test_rejects_invalid_offsets():
    with pytest.raises(RuntimeError, match="invalid expert offsets"):
        fp8._row_layout(torch.tensor([2, 1, 4]), 4, 128)


@pytest.mark.parametrize("fp8_dx", [False, True])
def test_deepgemm_vjp_and_parameter_cache(monkeypatch, fp8_dx):
    rng = torch.Generator().manual_seed(227)
    x = torch.randn(5, 256, generator=rng).bfloat16().requires_grad_()
    w = torch.nn.Parameter(torch.randn(3, 256, 128, generator=rng))
    offs = torch.tensor([2, 2, 5], dtype=torch.int32)
    grad = torch.randn(5, 128, generator=rng).bfloat16()
    calls = []

    def cast(w):
        calls.append(w.data_ptr())
        return _weight_cast(w)

    monkeypatch.setattr(fp8, "_backend", lambda: _CPUDeepGEMM())
    monkeypatch.setattr(fp8, "cast_rows_to_fp8", _row_cast)
    monkeypatch.setattr(fp8, "cast_weight_blocks_to_fp8", cast)
    monkeypatch.setattr(F, "grouped_mm", _grouped_mm, raising=False)
    monkeypatch.setenv("HALO_OPT_HF_FP8_DX", str(int(fp8_dx)))
    y = fp8._FP8ExpertMM.apply(x, w, offs)
    q_w = _weight_value(_weight_cast(w.detach().transpose(1, 2))).transpose(1, 2)

    def quantized_rows(z, floor):
        a, s = _row_cast(z, torch.arange(len(z)), z.size(1), floor)
        return a.float() * s.repeat_interleave(128, 1)

    expected = _grouped_mm(quantized_rows(x, 1e-4), q_w, offs=offs).bfloat16()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    y.backward(grad)
    expected_dx = (
        _grouped_mm(quantized_rows(grad, 0), q_w.transpose(1, 2), offs=offs).bfloat16()
        if fp8_dx
        else _grouped_mm(grad, w.detach().bfloat16().transpose(1, 2), offs=offs)
    )
    torch.testing.assert_close(x.grad, expected_dx, rtol=0, atol=0)
    torch.testing.assert_close(w.grad, _grouped_mm(x.detach().T, grad, offs=offs).float(), rtol=0, atol=0)
    assert calls == [w.data_ptr()]
    assert torch.equal(y, fp8.packed_projection(x.detach(), w, offs))
    with torch.no_grad():
        w.add_(0.25)
    assert not torch.equal(y, fp8.packed_projection(x.detach(), w, offs))
    assert calls == [w.data_ptr()] * 2


def test_empty_fp8_vjp():
    x = torch.zeros(0, 128, dtype=torch.bfloat16, requires_grad=True)
    w = torch.nn.Parameter(torch.ones(2, 128, 256))
    y = fp8._FP8ExpertMM.apply(x, w, torch.zeros(2, dtype=torch.int32))
    y.sum().backward()
    assert y.shape == (0, 256)
    assert x.grad.shape == x.shape and torch.equal(w.grad, torch.zeros_like(w))


@pytest.mark.parametrize("mutate", [False, True])
def test_gate_retention_ownership_and_version(mutate):
    master = torch.nn.Parameter(torch.ones(1, 2, 2))
    owner = SimpleNamespace(gate_up_proj=master, _halo_gate_byte_cap=32)
    offsets = torch.tensor([1], dtype=torch.int32)
    gate = torch.rand(1, 2)
    scope = RecomputeScope()
    with scope, torch.no_grad():
        retain_gate_up(owner, offsets, gate)
    assert take_gate_up(owner, offsets.clone()) is None
    with scope:
        if mutate:
            with torch.no_grad():
                master.add_(1)
            with pytest.raises(RuntimeError, match="master changed"):
                take_gate_up(owner, offsets)
        else:
            assert torch.equal(take_gate_up(owner, offsets), gate)
    assert take_gate_up(owner, offsets) is None


def test_gate_caps_respect_memory_and_selected_checkpoint_policy():
    prices = [8, 8, 12, 8, 24]
    assert gate_retention_caps(prices, 0) == [0] * 5
    caps = gate_retention_caps(prices, 52)
    assert caps == [0, 10, 0, 10, 30]
    assert checkpointed_gate_caps(caps, 2, 0) == [0, 0, 0, 0, 30]
    assert checkpointed_gate_caps(caps, 1, 2) == [0, 10, 0, 0, 0]
    assert checkpointed_gate_caps(caps, 0, 0) == [0] * 5


def test_gate_retention_respects_frame_price_and_live_limit():
    gate = torch.rand(3, 5)
    owner = SimpleNamespace(gate_up_proj=torch.nn.Parameter(torch.ones(1, 2, 2)), _halo_price_eager_activations=True)
    offsets = torch.tensor([len(gate)], dtype=torch.int32)
    scope = RecomputeScope()
    with scope, torch.no_grad():
        retain_gate_up(owner, offsets, gate)
    assert owner._halo_measured_gate_bytes == gate.nbytes and take_gate_up(owner, offsets) is None
    owner._halo_price_eager_activations = False
    owner._halo_gate_byte_cap = gate.nbytes - 1
    with RecomputeScope(), torch.no_grad():
        retain_gate_up(owner, offsets, gate)
    assert take_gate_up(owner, offsets) is None


def test_outstanding_checkpoint_frames_share_one_cap_and_charge_backing_storage():
    slab = torch.rand(4, 8)
    view = slab[:1]
    owner = SimpleNamespace(gate_up_proj=torch.nn.Parameter(torch.ones(1, 2, 2)), _halo_gate_byte_cap=view.nbytes)
    a, b = torch.tensor([1]), torch.tensor([1])
    with RecomputeScope(), torch.no_grad():
        retain_gate_up(owner, a, view)
    assert take_gate_up(owner, a) is None

    owner._halo_gate_byte_cap = slab.nbytes
    with RecomputeScope(), torch.no_grad():
        retain_gate_up(owner, a, view)
    with RecomputeScope(), torch.no_grad():
        retain_gate_up(owner, b, view)
    assert take_gate_up(owner, b) is None
    first = take_gate_up(owner, a)
    assert first.data_ptr() == slab.data_ptr()
    del first
    with RecomputeScope(), torch.no_grad():
        retain_gate_up(owner, b, view)
    assert take_gate_up(owner, b).data_ptr() == slab.data_ptr()


@pytest.mark.parametrize("save_gate", [False, True])
@pytest.mark.parametrize("small_tail", [False, True])
def test_replay_projection_count_and_all_gradients(monkeypatch, save_gate, small_tail):
    rng = torch.Generator().manual_seed(93)
    x, g, up, down = (
        torch.randn(shape, generator=rng).requires_grad_() for shape in [(4, 6), (4, 1), (1, 6, 8), (1, 4, 6)]
    )
    idx = torch.arange(4)
    offsets = torch.tensor([4], dtype=torch.int32)
    plan = SimpleNamespace(
        token_indices=idx,
        inv_map=idx[:, None],
        offsets=offsets,
        destinations=idx,
        permute_weights=lambda weights: weights.flatten(),
    )
    gate_up = x @ up[0]
    left, right = gate_up.chunk(2, -1)
    expected = (left * right @ down[0]) * g
    cot = torch.randn(expected.shape, generator=rng)
    expected_grads = torch.autograd.grad(expected, (x, g, up, down), cot)
    calls = []

    def project(packed, data, w, offs, *, transpose=False):
        calls.append((w is up, transpose))
        return data @ (w[0].T if transpose else w[0])

    monkeypatch.setattr(overlap, "_project", project)
    monkeypatch.setattr(F, "grouped_mm", _grouped_mm, raising=False)
    monkeypatch.setattr(overlap, "packed_glu_forward", lambda z, _: z.chunk(2, -1)[0] * z.chunk(2, -1)[1])
    monkeypatch.setattr(
        overlap,
        "packed_glu_backward",
        lambda z, dz, _: torch.cat((dz * z.chunk(2, -1)[1], dz * z.chunk(2, -1)[0]), -1),
    )
    monkeypatch.setenv("HALO_OPT_EP_SKIP_REPLAY_GATHER", "1")
    monkeypatch.setenv("HALO_OPT_MOE_RECOMPUTE_EXPERT_OUT_ELEMS", str(100000 if small_tail else 1))
    owner = SimpleNamespace(
        _fused_glu_mul=None,
        gate_up_proj=up,
        _halo_gate_byte_cap=gate_up.nbytes if save_gate else 0,
        dispatcher=SimpleNamespace(
            get_recomputed_combine=lambda **kw: expected.detach(),
            combine_backward=lambda cot, h: cot,
            dispatch_backward_async=lambda dx, dg, h: (dx, dg, SimpleNamespace(current_stream_wait=lambda: None)),
        ),
    )
    scope = RecomputeScope()
    with scope, torch.no_grad():
        retain_gate_up(owner, offsets, gate_up)
    with scope:
        result = overlap.overlapped_ep_expert_block(x, g, up, down, (x, None, g, None, None), owner, plan)
    assert calls == ([(True, False)] if not save_gate else []) + ([(False, False)] if small_tail else [])
    grads = torch.autograd.grad(result, (x, g, up, down), cot)
    assert calls.count((False, False)) == 1
    for got, want in zip(grads, expected_grads, strict=True):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("empty_receive", [True, False])
def test_no_local_assignment_replays_collectives_and_zero_gradients(monkeypatch, empty_receive):
    x = torch.randn(3, 4, requires_grad=True)
    routing = torch.rand(3, 1, requires_grad=True)
    recv = x.detach()[:0] if empty_receive else x.detach()
    alphas = routing.detach()[: len(recv)]
    banks = (
        [None, None]
        if empty_receive
        else [torch.nn.Parameter(torch.randn(1, 4, 4)), torch.nn.Parameter(torch.randn(1, 2, 4))]
    )
    calls = []

    def combine(*args, **kwargs):
        calls.append("combine")
        return torch.zeros_like(x)

    def reverse_dispatch(dx, dw, handle):
        assert dx.shape == recv.shape and dw.shape == alphas.shape
        assert dx.count_nonzero() == dw.count_nonzero() == 0
        calls.append("reverse")
        return (
            torch.zeros_like(x),
            torch.zeros_like(routing),
            SimpleNamespace(current_stream_wait=lambda: calls.append("wait")),
        )

    owner = SimpleNamespace(
        _fused_glu_mul=None,
        dispatcher=SimpleNamespace(
            combine=combine,
            get_recomputed_combine=combine,
            combine_backward=lambda out, handle: out[: len(recv)],
            dispatch_backward_async=reverse_dispatch,
        ),
    )
    plan = SimpleNamespace(
        token_indices=torch.empty(0, dtype=torch.long),
        offsets=torch.tensor([0]),
        inv_map=torch.zeros_like(alphas, dtype=torch.long),
        destinations=torch.zeros_like(alphas, dtype=torch.long).reshape(-1),
        permute_weights=lambda w: w.flatten()[:0],
    )
    monkeypatch.setattr(overlap, "_project", lambda *args: pytest.fail("empty receive issued a GEMM"))
    monkeypatch.setenv("HALO_OPT_EP_SKIP_REPLAY_GATHER", "1")
    scope = RecomputeScope()
    with scope:
        pass
    with scope:
        result = overlap.overlapped_ep_expert_block(x, routing, *banks, (recv, None, alphas, None, None), owner, plan)
    result.sum().backward()
    assert calls == ["combine", "reverse", "wait"]
    assert all(t.grad.count_nonzero() == 0 for t in (x, routing, *(w for w in banks if w is not None)))


@pytest.mark.parametrize("variant", ["weight", "activation", "dX"])
def test_hopper_cast_compiles_offline(variant):

    if variant == "weight":
        kernel = casts._blocks_kernel
        types = ["*fp32", "*fp8e4nv", "*fp32", *(["i32"] * 5)]
        constants = {"TILE": 128, "FLOOR": 1e-4, "FMAX": 448.0}
        warps = 4
    else:
        kernel = casts._rows_kernel
        types = ["*bf16", "*i32", "*fp8e4nv", "*fp32", *(["i32"] * 4)]
        constants = {"ROWS": 16, "TILE": 128, "FLOOR": 0.0 if variant == "dX" else 1e-4, "FMAX": 448.0}
        warps = 1
    signature = dict(zip(kernel.arg_names, types, strict=False))
    signature.update(dict.fromkeys(constants, "constexpr"))
    out = triton.compile(
        ASTSource(kernel, signature, constants), target=GPUTarget("cuda", 90, 32), options={"num_warps": warps}
    )
    assert out.asm["cubin"].startswith(b"\x7fELF") and ".target sm_90" in out.asm["ptx"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
