"""Exercise the CUDA optimizer's descriptor lookup, gradient sum and pointwise math on the CPU."""

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from halo.kernels.cuda_nvrtc import adamw, startup

# The host loop replaces warp reductions and the grid barrier. All element math comes from the CUDA source.
_HARNESS = r"""
#include "adamw.cu"
using namespace clipped_adam;
extern "C" float host_step(const Row* rows, int count, Index tiles, const Hyper* h,
                           float limit, float external, bool skip, bool scaled) {
    constexpr int blocks = 3;
    float sum = 0.f;
    for (int b = 0; b < blocks; ++b)
        for (int t = 0; t < Threads; ++t)
            sum += squares(rows, count, tiles, b, blocks, t);
    float norm = external < 0 ? sqrtf(sum) : external;
    if (apply_step(norm, &skip)) {
        for (Index tile = 0; tile < tiles; ++tile) {
            const Row& r = locate(rows, count, tile);
            Index first = (tile - r.first) * Tile;
            for (int t = 0; t < (scaled ? Tile / 8 : Threads); ++t) {
                if (scaled) update_tile(r, first, t, clip(norm, limit), *h);
                else update(r, first + t * 4, clip(norm, limit), *h);
            }
        }
    }
    return norm;
}
"""


@pytest.fixture(scope="module")
def host_step(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("The CPU harness needs a C++ compiler")
    out = tmp_path_factory.mktemp("adamw") / "host.so"
    subprocess.run(
        [
            compiler,
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            "-I",
            str(Path(adamw.__file__).parent),
            "-",
            "-o",
            str(out),
        ],
        input=_HARNESS,
        text=True,
        check=True,
    )
    fn = ctypes.CDLL(str(out)).host_step
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_bool,
        ctypes.c_bool,
    ]
    fn.restype = ctypes.c_float

    def run(updates, limit=0.75, external=-1.0, skip=False, step=1, *, scaled=False):
        rows, tiles = adamw._descriptors(updates)
        table = torch.tensor(rows, dtype=torch.int64)
        h = torch.tensor(adamw._coefficients(step, 0.125, (0.5, 0.75), 1e-8, 0.25), dtype=torch.float32)
        return fn(table.data_ptr(), len(rows), tiles, h.data_ptr(), limit, external, skip, scaled)

    return run


def _state(n, dtype=torch.float32, seed=0, decay=True):
    generator = torch.Generator().manual_seed(1701 + n)
    p = torch.randn(n, dtype=dtype, generator=generator)
    return adamw.AdamTensor(
        p, torch.randn(n, dtype=dtype, generator=generator), torch.zeros_like(p), torch.zeros_like(p), seed, decay
    )


@pytest.mark.parametrize("limit", [0.0, 0.75, math.inf])
def test_fp32_matches_eager_adamw(host_step, limit):
    updates = [_state(n, decay=bool(i % 2)) for i, n in enumerate((1, 0, 1025, 4133))]
    params, groups = [], []
    for u in updates:
        param = torch.nn.Parameter(u.param.clone())
        params.append(param)
        groups.append({"params": [param], "weight_decay": 0.25 if u.decay else 0.0})
    opt = torch.optim.AdamW(groups, lr=0.125, betas=(0.5, 0.75), eps=1e-8, foreach=False)
    for step in range(1, 5):
        for u, param in zip(updates, params, strict=True):
            u.grad.mul_(-0.75).add_(step / 100)
            param.grad = u.grad.clone()
        reference = torch.nn.utils.clip_grad_norm_(params, limit or math.inf)
        opt.step()
        assert host_step(updates, limit=limit, step=step) == pytest.approx(float(reference), rel=2e-6)
        for u, param in zip(updates, params, strict=True):
            torch.testing.assert_close(u.param, param)
            torch.testing.assert_close(u.exp_avg, opt.state[param]["exp_avg"])
            torch.testing.assert_close(u.exp_avg_sq, opt.state[param]["exp_avg_sq"])


def test_bf16_stochastic_rounding_and_external_norm(host_step):
    # Known Philox4x32-10 vector for key=0 and counter=0 in the optimizer's interleaved element order.
    noise = torch.tensor([0x6627E8D5, 0xBC57AC4C, 0xE169C58D, 0x9B00DBD8])
    u = _state(4, dtype=torch.bfloat16)
    other = _state(7)
    scale = torch.tensor(0.75 / (7.0 + 1e-6)).bfloat16()
    grad = (u.grad * scale).float()
    m, v = grad * 0.5, (grad * 0.25) * grad
    p = u.param.float() * (1 - 0.125 * 0.25) - (m * 0.25) / (v.sqrt() / 0.5 + 1e-8)
    assert host_step([other, u], external=7.0) == 7.0
    assert torch.equal(u.exp_avg, m.bfloat16())
    for actual, expected, draw in ((u.param, p, noise & 65535), (u.exp_avg_sq, v, noise >> 16)):
        raw = ((expected.view(torch.int32).long() + draw) >> 16).to(torch.int16)
        assert torch.equal(actual.view(torch.int16), raw)


@pytest.mark.parametrize("bad", [math.inf, math.nan, None])
def test_invalid_norm_or_skip_keeps_all_state(host_step, bad):
    updates = [_state(11), _state(19, dtype=torch.bfloat16)]
    if bad is not None:
        updates[-1].grad[7] = bad
    snapshots = [x.clone() for u in updates for x in u[:4]]
    norm = host_step(updates, skip=bad is None)
    assert math.isfinite(norm) == (bad is None)
    for before, after in zip(snapshots, (x for u in updates for x in u[:4]), strict=True):
        torch.testing.assert_close(before, after, atol=0, rtol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("offset", [0, 1])
def test_scaled_update_preserves_counters_and_tails(host_step, dtype, offset):
    scalar, scaled = [], []
    for n in (3, 8, 515, 1023, 1024, 1029):
        ref = _state(n, dtype, seed=2301)
        scalar.append(ref)
        # A slice of just one argument must also force safe scalar accesses.
        grad = torch.empty(n + offset, dtype=dtype)[offset:]
        grad.copy_(ref.grad)
        scaled.append(adamw.AdamTensor(ref.param.clone(), grad, ref.exp_avg.clone(), ref.exp_avg_sq.clone(), ref.seed))
    for step in (1, 2):
        host_step(scalar, external=3.5, step=step)
        host_step(scaled, external=3.5, step=step, scaled=True)
        for a, b in zip(scalar, scaled, strict=True):
            for x, y in zip(a[:4], b[:4], strict=True):
                assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


def test_adamw_startup_check(monkeypatch, host_step):
    def step(module, updates, hparams, scale, skip, divisor):
        assert hparams == adamw._coefficients(1, 0.125, (0.5, 0.75), 1e-8, 0.25)
        host_step(updates, limit=0, skip=bool(skip), scaled=True)
        return True

    monkeypatch.setattr(adamw, "bucket_norm_sq", lambda grads: sum(g.float().square().sum() for g in grads))
    monkeypatch.setattr(adamw, "step_with_scale_", step)
    startup.verify("adamw", torch.device("cpu"), object())


def test_guarded_dispatch():
    state = _state(4)
    assert adamw.try_clip_adamw_([state], step=1, lr=0.1, max_norm=1) is None
    with pytest.raises(ValueError, match="overlap"):
        adamw._descriptors([state, state])
    with pytest.raises(ValueError, match="overlap"):
        adamw._descriptors([state], state.param[:1])
    with pytest.raises(ValueError, match="seed"):
        adamw._descriptors([_state(2, torch.bfloat16, None)])
    with pytest.raises(ValueError, match="contiguous"):
        adamw._descriptors([state._replace(grad=torch.ones(8)[::2])])
    with pytest.raises(ValueError, match="invalid"):
        adamw._coefficients(0, 1.0, (0.9, 0.999), 1e-8, 0.1)


def test_norm_bucket_preserves_dtype_offsets_and_no_writes(monkeypatch):
    captured = []
    bf = torch.ones(1025, dtype=torch.bfloat16)
    fp = torch.ones(17)

    def launch(module, shards, rows, tiles, *args, norm_only):
        captured.append((rows, tiles, norm_only))
        return torch.tensor(1042.0)

    monkeypatch.setattr(adamw, "warmed", lambda *_: object())
    monkeypatch.setattr(adamw, "_launch", launch)
    assert adamw.bucket_norm_sq([bf, fp[:0], fp]) == 1042
    assert captured == [
        (
            [
                [0, bf.data_ptr(), 0, 0, 1025, 0, 2, 0],
                [0, fp.data_ptr(), 0, 0, 17, 2, 0, 0],
            ],
            3,
            True,
        )
    ]
    assert adamw.bucket_norm_sq([fp[::2]]) is None
    assert adamw.bucket_norm_sq([fp.to(torch.float64)]) is None
    assert adamw.bucket_norm_sq([fp[:0]]) is None
    assert len(captured) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
