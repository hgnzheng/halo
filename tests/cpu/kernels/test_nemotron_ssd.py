"""Check the two segmented, grouped scan gradients on partial and full query tiles."""

import pytest
import torch

from halo.kernels import nemotron_ssd
from halo.models.families.nemotron_h import _document_chunk_scan
from tests.common.repo import probe_findings


def _check_group_gradients():
    torch.manual_seed(27)
    torch.set_num_threads(1)
    length, heads, width, keys = 117, 2, 64, 128
    positions = torch.arange(nemotron_ssd.CHUNK)
    segment = (positions >= 53).int()
    encoded = torch.where(positions == 53, -1 - segment, segment)
    values = torch.randint(-1, 2, (1, length, heads, width)).float()
    grad = torch.randint(-1, 2, values.shape).float()
    q = torch.randint(-1, 2, (1, length, 1, keys)).bfloat16()
    k = torch.randint(-1, 2, q.shape).bfloat16()
    zeros = torch.zeros(heads, 1, len(positions))
    meta = zeros, encoded, zeros, zeros, torch.zeros(heads, 1)
    state = torch.zeros(heads, 1, keys, width)
    scores = grad[0].transpose(0, 1) @ values[0].permute(1, 2, 0)
    mask = (segment[:, None] == segment[None, :]).tril()[:length, :length]
    scores.mul_(mask)
    for op, matrix, other, original in (("dq", scores, k, q), ("dk", scores.mT, q, k)):
        scalar = torch.empty(heads, 2, len(positions))
        got = nemotron_ssd._rows(op, q, k, values, grad, state, meta, scalar)
        expected = matrix @ other[0, :, 0].float()
        torch.testing.assert_close(got[0, :, 0], expected.sum(0).bfloat16(), rtol=0, atol=0)
        products = expected * original[0, :, 0].float()
        partial = products.unflatten(-1, (2, 64)).sum(-1).mT
        torch.testing.assert_close(scalar[:, :, :length], partial, rtol=0, atol=0)


def test_grouped_scan_adjoint():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.test_nemotron_ssd import _check_group_gradients
_check_group_gradients()
print("SCAN_FINDINGS:")
"""
    assert probe_findings(script, "SCAN_FINDINGS:") == []


def _check_boundaries():
    torch.manual_seed(41)
    torch.set_num_threads(1)
    for length, cuts, cache in ((391, [17, 128, 131, 277, 384], True), (385, [], False)):

        def sample(*shape, dtype=torch.bfloat16):
            return (torch.randn(shape) * 0.12).to(dtype).requires_grad_()

        x, dt = sample(1, length, 2, 64), sample(1, length, 2)
        a = torch.tensor([-0.015, -0.033], requires_grad=True)
        b, c = sample(1, length, 1, 128), sample(1, length, 1, 128)
        d, bias = sample(2, dtype=torch.float32), sample(2, dtype=torch.float32)
        params = x, dt, a, b, c, d, bias
        dy = torch.randn_like(x, dtype=torch.float32) * 0.12
        ids = (torch.bucketize(torch.arange(length), torch.tensor(cuts), right=True) % 2)[None] if cuts else None
        limits = (0.0, 2.0)
        actual = nemotron_ssd.tiled_chunk_scan(*params, True, limits, ids, {} if cache else None)
        reference = _document_chunk_scan(x, dt, a, b, c, 128, d, bias, None, True, limits, False, ids)
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=1e-5)
        got = torch.autograd.grad(actual, params, dy)
        expected = torch.autograd.grad(reference, params, dy)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(nemotron_ssd, "_head_rows", lambda device: nemotron_ssd.ROWS)
            wide = nemotron_ssd.tiled_chunk_scan(*params, True, limits, ids, {} if cache else None)
            assert torch.equal(actual, wide)
            for narrow, original in zip(got, torch.autograd.grad(wide, params, dy), strict=True):
                assert torch.equal(narrow, original)
        for grad, target in zip(got, expected, strict=True):
            # Reductions use different partitions. Bound relative L2 error
            # after rounding the shared key and query gradients to BF16.
            assert torch.isfinite(grad).all()
            tol = 0.003 if target is expected[-1] else 0.0003
            assert (grad.float() - target.float()).norm() <= tol * target.float().norm()


def test_fused_boundaries():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import nemotron_ssd
assert nemotron_ssd._PRECISION == "compensated_bf16"
assert bool(nemotron_ssd._IEEE) is True
assert bool(nemotron_ssd._COMPENSATED_BF16) is True
from tests.cpu.kernels.test_nemotron_ssd import _check_boundaries
_check_boundaries()
print("BOUNDARY_FINDINGS:")
"""
    assert probe_findings(script, "BOUNDARY_FINDINGS:") == []


def test_precision_mode_selection_and_ieee_fallback(monkeypatch):
    from halo.env import nemotron_ssd_precision  # noqa: PLC0415

    monkeypatch.delenv("HALO_NEMOTRON_SSD_PRECISION", raising=False)
    monkeypatch.delenv("HALO_NEMOTRON_SSD_IEEE", raising=False)
    assert nemotron_ssd_precision() == "compensated_bf16"

    monkeypatch.setenv("HALO_NEMOTRON_SSD_IEEE", "0")
    assert nemotron_ssd_precision() == "tf32"
    monkeypatch.setenv("HALO_NEMOTRON_SSD_IEEE", "1")
    assert nemotron_ssd_precision() == "ieee"

    for mode in ("compensated_bf16", "ieee", "tf32"):
        monkeypatch.setenv("HALO_NEMOTRON_SSD_PRECISION", mode)
        assert nemotron_ssd_precision() == mode

    monkeypatch.setenv("HALO_NEMOTRON_SSD_PRECISION", "bogus")
    with pytest.raises(ValueError, match="HALO_NEMOTRON_SSD_PRECISION"):
        nemotron_ssd_precision()

    # Unsupported pre-Ampere CUDA devices fall back to exact IEEE FP32.
    nemotron_ssd._supports_compensated_bf16.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
        assert nemotron_ssd._supports_compensated_bf16(torch.device("cuda", 0)) is False
        nemotron_ssd._supports_compensated_bf16.cache_clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (9, 0))
        assert nemotron_ssd._supports_compensated_bf16(torch.device("cuda", 0)) is True
    finally:
        nemotron_ssd._supports_compensated_bf16.cache_clear()


def test_explicit_ieee_mode_boundaries():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
os.environ["HALO_NEMOTRON_SSD_PRECISION"] = "ieee"
from halo.kernels import nemotron_ssd
assert nemotron_ssd._PRECISION == "ieee"
assert bool(nemotron_ssd._IEEE) is True
assert bool(nemotron_ssd._COMPENSATED_BF16) is False
from tests.cpu.kernels.test_nemotron_ssd import _check_boundaries
_check_boundaries()
print("IEEE_FINDINGS:")
"""
    assert probe_findings(script, "IEEE_FINDINGS:") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
