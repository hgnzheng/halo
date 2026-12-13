"""The single-group expert divide handed to AdamWBF16 trains as the sweep's pass over the expert gradients does: the
CUDA update's expert factor (its element math compiled for the host), the norm's scaled expert bucket, and the step
that falls back to the sweep's own divide."""

import ctypes
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import halo.optimizers.adamw_bf16 as adamw_bf16
from halo.kernels.cuda_nvrtc import adamw
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.ep_layers import EPLayersMixin
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin
from halo.trainers.parallelism.grad_sync import GradientSyncMixin

DIVISOR = 8
# The deferred branch of clip_adamw and its norm bucket, around the CUDA source's own element math.
_HARNESS = r"""
#include "adamw.cu"
using namespace clipped_adam;
extern "C" void host_deferred(const Row* rows, int count, Index tiles, const Hyper* h,
                              const float* deferred, float expert_scale) {
    float scale = deferred ? *deferred : clip(0.f, 0.f);
    for (Index tile = 0; tile < tiles; ++tile) {
        const Row& r = locate(rows, count, tile);
        for (int t = 0; t < Threads; ++t)
            update(r, (tile - r.first) * Tile + t * 4, (r.flags & 8) ? scale*expert_scale : scale, *h);
    }
}
extern "C" float host_squares(const Row* rows, int count, Index tiles) {
    constexpr int blocks = 3;
    float sum = 0.f;
    for (int b = 0; b < blocks; ++b)
        for (int t = 0; t < Threads; ++t)
            sum += squares(rows, count, tiles, b, blocks, t);
    return sum;
}
"""


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("The CPU harness needs a C++ compiler")
    out = tmp_path_factory.mktemp("adamw_expert") / "host.so"
    subprocess.run(
        [compiler, "-x", "c++", "-std=c++17", "-O2", "-ffp-contract=off", "-shared", "-fPIC"]
        + ["-I", str(Path(adamw.__file__).parent), "-", "-o", str(out)],
        input=_HARNESS,
        text=True,
        check=True,
    )
    library = ctypes.CDLL(str(out))
    library.host_deferred.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
    ]
    library.host_deferred.restype = None
    library.host_squares.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
    library.host_squares.restype = ctypes.c_float

    def step(updates, scale, expert_scale):
        rows, tiles = adamw._descriptors(updates)
        table = torch.tensor(rows, dtype=torch.int64)
        h = torch.tensor(adamw._coefficients(3, 0.125, (0.5, 0.75), 1e-8, 0.25), dtype=torch.float32)
        pointer = None if scale is None else scale.data_ptr()
        library.host_deferred(table.data_ptr(), len(rows), tiles, h.data_ptr(), pointer, expert_scale)

    def squares(grads):
        rows, tiles = [], 0
        for g in grads:
            rows.append([0, g.data_ptr(), 0, 0, g.numel(), tiles, 2 * int(g.dtype == torch.bfloat16), 0])
            tiles += (g.numel() + adamw._TILE - 1) // adamw._TILE
        table = torch.tensor(rows, dtype=torch.int64)
        return library.host_squares(table.data_ptr(), len(rows), tiles)

    return SimpleNamespace(step=step, squares=squares)


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.dtype == torch.bfloat16 else torch.int32)


def _gradient(n: int, dtype: torch.dtype, generator: torch.Generator, floor: float) -> torch.Tensor:
    """Magnitudes from ``floor`` to 1e3, with exact and signed zeros."""
    span = torch.log10(torch.tensor(1e3 / floor)).item()
    exponent = torch.rand(n, generator=generator) * span + torch.log10(torch.tensor(floor)).item()
    grad = (torch.randn(n, generator=generator).sign() * 10.0**exponent).to(dtype)
    grad[::97] = 0.0
    grad[5::101] = -0.0
    return grad


def _states(dtype: torch.dtype, expert: bool, floor: float) -> list[adamw.AdamTensor]:
    generator = torch.Generator().manual_seed(4242)
    states = []
    for index, n in enumerate((4133, 1025, 17)):
        p = torch.randn(n, dtype=dtype, generator=generator)
        m = (torch.randn(n, generator=generator) * 1e-2).to(dtype)
        v = (torch.rand(n, generator=generator) * 1e-3).to(dtype)
        grad = _gradient(n, dtype, generator, floor)
        # The middle tensor stays a replicated parameter in both runs.
        states.append(adamw.AdamTensor(p, grad, m, v, 1000 + index, True, expert and index != 1))
    return states


# The clip coefficient the trainer hands over, absent with clipping off, and one far below every gradient here.
SCALES = (None, 0.37219, 1.0, 3.1e-9)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
@pytest.mark.parametrize("scale", SCALES)
def test_the_updates_expert_factor_matches_a_divided_gradient_bit_for_bit(host, dtype, scale):
    """Over every gradient the divide leaves normal in its dtype: 1/8 then moves only the exponent."""
    coefficient = None if scale is None else torch.tensor(scale, dtype=torch.float32)
    divided = _states(dtype, False, 1e-30)
    for index, state in enumerate(divided):
        if index != 1:
            state.grad.mul_(1.0 / DIVISOR)
    host.step(divided, coefficient, 1.0)
    folded = _states(dtype, True, 1e-30)
    before = [state.grad.clone() for state in folded]
    host.step(folded, coefficient, 1.0 / DIVISOR)
    for want, got, grad in zip(divided, folded, before, strict=True):
        assert torch.equal(_bits(got.grad), _bits(grad)), "the folded step must leave the gradient undivided"
        for name in ("param", "exp_avg", "exp_avg_sq"):
            assert torch.equal(_bits(getattr(want, name)), _bits(getattr(got, name))), name


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
def test_the_norms_scaled_expert_bucket_matches_the_divided_gradients(host, dtype):
    generator = torch.Generator().manual_seed(11)
    grads = [_gradient(n, dtype, generator, 1e-12) for n in (4133, 1025, 17)]
    divided = [grad * (1.0 / DIVISOR) for grad in grads]
    want = torch.tensor(host.squares(divided), dtype=torch.float32)
    got = torch.tensor(host.squares(grads), dtype=torch.float32) * (1.0 / (DIVISOR * DIVISOR))
    assert want.view(torch.int32) == got.view(torch.int32)
    assert want > 0


def _named_params(dtype: torch.dtype) -> list[tuple[str, nn.Parameter]]:
    generator = torch.Generator().manual_seed(5)
    params = [nn.Parameter(torch.randn(8, 6, generator=generator).to(dtype)) for _ in range(3)]
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 3).to(dtype)
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _divide(grads):
    def divide():
        for grad in grads:
            grad.div_(DIVISOR)

    return divide


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float32), ids=("bf16", "fp32"))
def test_a_step_off_the_cuda_update_divides_first(dtype):
    """No CUDA module is warm on the CPU, so the step takes the Triton-free path and must run the sweep's divide."""
    reference = _named_params(dtype)
    for _name, p in reference[:2]:
        p.grad.div_(DIVISOR)
    stepped = AdamWBF16(reference, lr=1e-2)
    stepped.step()

    named = _named_params(dtype)
    optimizer = AdamWBF16(named, lr=1e-2)
    experts = [p for _name, p in named[:2]]
    assert not optimizer.folds_expert_grad_divisor(experts, DIVISOR)
    optimizer.defer_expert_grad_divisor({id(p) for p in experts}, DIVISOR, _divide([p.grad for p in experts]))
    assert optimizer.pending_expert_grad_divisor == DIVISOR
    optimizer.step()
    assert optimizer.pending_expert_grad_divisor == 1
    for (_n, want), (_m, got) in zip(reference, named, strict=True):
        assert torch.equal(_bits(want.detach()), _bits(got.detach()))
        assert torch.equal(_bits(want.grad), _bits(got.grad))
        assert torch.equal(_bits(stepped.state[want]["exp_avg"]), _bits(optimizer.state[got]["exp_avg"]))


def test_the_cuda_update_takes_the_divide_and_the_sweeps_pass_is_skipped(monkeypatch):
    named = _named_params(torch.bfloat16)
    optimizer = AdamWBF16(named, lr=1e-2)
    experts = [p for _name, p in named[:2]]
    seen, divided = [], []
    monkeypatch.setattr(optimizer, "_cuda_step", lambda *args: seen.append(args) or True)
    ids = {id(p) for p in experts}
    optimizer.defer_expert_grad_divisor(ids, DIVISOR, lambda: divided.append(True))
    optimizer.step()
    assert seen == [(None, None, ids, DIVISOR)] and not divided
    optimizer.step()
    assert seen[1] == (None, None), "one step consumes the divide"


def test_discarded_gradients_take_their_divide_with_them():
    named = _named_params(torch.bfloat16)
    optimizer = AdamWBF16(named, lr=1e-2)
    optimizer.defer_expert_grad_divisor({id(named[0][1])}, DIVISOR, lambda: None)
    optimizer.zero_grad()
    assert optimizer.pending_expert_grad_divisor == 1


def test_only_a_warm_cuda_update_a_power_of_two_and_stepped_experts_fold(monkeypatch):
    named = _named_params(torch.bfloat16)
    optimizer = AdamWBF16(named, lr=1e-2)
    experts = [p for _name, p in named[:2]]
    assert not optimizer.folds_expert_grad_divisor(experts, DIVISOR)
    monkeypatch.setattr(adamw_bf16, "warmed", lambda *_: object())
    assert optimizer.folds_expert_grad_divisor(experts, DIVISOR)
    assert not optimizer.folds_expert_grad_divisor(experts, 6), "1/6 is not the sweep's product"
    assert not optimizer.folds_expert_grad_divisor(experts, 1)
    assert not optimizer.folds_expert_grad_divisor([*experts, nn.Parameter(torch.ones(2))], DIVISOR)
    assert not AdamWBF16(named, lr=1e-2, use_triton=False).folds_expert_grad_divisor(experts, DIVISOR)


class _Trainer(EPLayersMixin, GradientClippingMixin, GradientSyncMixin):
    """One EP group on one rank: the sweep divides, and nothing reduces."""

    def __init__(self, named, optimizer, experts):
        self.optimizer = optimizer
        self.model = nn.Module()
        for name, p in named:
            self.model.register_parameter(name, p)
        self.state = SimpleNamespace(global_step=0)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            stage_world_size=DIVISOR,
            expert_tp_size=1,
            expert_replica_group=None,
            fp32_grad_reduce=True,
            dispatch_ep_group=None,
            expert_tp_group=None,
        )
        self._device_mesh = None
        self._fsdp_wrapped = False
        self._pp_chain_group = None
        self._expert_ids = {id(p) for p in experts}

    def _top_level_model(self):
        return self.model

    def _get_sharded_expert_param_ids(self):
        return self._expert_ids

    def _get_ep_param_ids(self):
        return self._expert_ids

    def _tp_sharded_plain_param_ids(self):
        return set()


@pytest.mark.parametrize("folds", (False, True), ids=("sweep", "handed-over"))
def test_the_sweep_hands_the_divide_over_and_the_norm_is_the_divided_one(monkeypatch, folds):
    reference = _named_params(torch.bfloat16)
    for _name, p in reference[:2]:
        p.grad.div_(DIVISOR)
    want = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for _n, p in reference])
    )

    named = _named_params(torch.bfloat16)
    before = [p.grad.clone() for _n, p in named]
    optimizer = AdamWBF16(named, lr=1e-2)
    if folds:
        monkeypatch.setattr(adamw_bf16, "warmed", lambda *_: object())
    trainer = _Trainer(named, optimizer, [p for _n, p in named[:2]])
    trainer._run_deferred_grad_sweep()
    norm = trainer._compute_global_grad_norm([p for _n, p in named])

    torch.testing.assert_close(norm, want, rtol=1e-6, atol=0)
    assert optimizer.pending_expert_grad_divisor == (DIVISOR if folds else 1)
    for index, ((_n, p), grad) in enumerate(zip(named, before, strict=True)):
        untouched = folds or index == 2
        assert torch.equal(p.grad, grad if untouched else grad / DIVISOR)
    with pytest.raises(RuntimeError, match="ran twice"):
        trainer._run_deferred_grad_sweep()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
