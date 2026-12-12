"""Parameter lifetime, cache invalidation and AdamW's two-output FP32 update."""

import gc
import os
import subprocess
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.expert_shadow import expert_shadow, finish_shadow_update, register_expert_shadow, shadow_for_update
from halo.optimizers import adamw_bf16 as adam


def test_shadow_invalidation_and_lifetime():
    layer = torch.nn.Linear(31, 17, bias=False)
    p = layer.weight
    assert expert_shadow(p) is None
    register_expert_shadow(p)
    first = expert_shadow(p)
    assert expert_shadow(p) is first and not first.requires_grad
    replacement = torch.zeros_like(p) + 3.25
    layer.load_state_dict({"weight": replacement})
    assert shadow_for_update(p) is None
    second = expert_shadow(p)
    assert second is not first and torch.equal(second, replacement.bfloat16())
    p.data = torch.ones_like(p)
    assert shadow_for_update(p) is None
    third = expert_shadow(p)
    assert torch.equal(third, torch.ones_like(third))
    assert list(layer.state_dict()) == ["weight"]
    ref = weakref.ref(third)
    del third, layer, p
    gc.collect()
    assert ref() is None


def test_concurrent_first_reads_create_one_copy(monkeypatch):
    master = torch.nn.Parameter(torch.arange(256, dtype=torch.float32))
    register_expert_shadow(master)
    native_to = torch.Tensor.to
    started, release = Event(), Event()
    calls = []

    def delayed(tensor, *args, **kwargs):
        calls.append(1)
        started.set()
        assert release.wait(5)
        return native_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", delayed)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(expert_shadow, master)
        assert started.wait(5)
        second = pool.submit(expert_shadow, master)
        release.set()
        assert first.result() is second.result()
    assert len(calls) == 1


def _updates():
    updates = []
    for i, n in enumerate((33, 49)):
        p = torch.nn.Parameter(torch.arange(n, dtype=torch.float32).mul_(1 / 64).sub_(0.5))
        state = {"step": 3, "exp_avg": torch.full_like(p, 0.01), "exp_avg_sq": torch.full_like(p, 0.001)}
        group = {"betas": (0.0, 0.0), "eps": 0.0, "lr": 0.0625, "weight_decay": 0.0}
        register_expert_shadow(p)
        expert_shadow(p)
        p.grad = torch.where(p.detach() > 0, 4.0, -2.0)
        updates.append(adam._fused_update(p, str(i), state, group))
    return updates


@pytest.mark.parametrize("skip", [True, False])
def test_clipped_fp32_master_and_shadow_kernel(skip):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1"}
    subprocess.run([sys.executable, __file__, str(int(skip))], check=True, env=env)


def _check_update(skip):
    """Run the raw-address multi-bank path using CPU storage in Triton's interpreter."""
    updates = _updates()
    reference = _updates()
    adam._tensors_per_launch = lambda device: 2

    for banks, emit in [(updates, True), (reference, False)]:
        if not emit:
            banks = [u._replace(shadow=None) for u in banks]
        index, hp, count = adam._launch_tables(banks)
        if emit:
            plan = adam._build_chunk_plan(True, banks, [0, 0], [0, 1])
            assert torch.equal(plan.idx_template[2], index[2])
        adam._launch_fused(banks, index, hp, count, torch.tensor(0.25), torch.tensor(skip), 2)

    for u, ref in zip(updates, reference, strict=True):
        for value, expected in zip(u.tensors, ref.tensors, strict=True):
            assert torch.equal(value, expected)
        assert torch.equal(u.shadow, u.param.detach().bfloat16())
        initial = torch.arange(u.param.numel(), dtype=torch.float32).mul_(1 / 64).sub_(0.5)
        if not skip:
            assert torch.equal(u.tensors[2], u.param.grad * 0.25)
            assert torch.equal(u.param, initial - 0.0625 * u.param.grad.sign())
        assert torch.equal(initial, u.param) == skip
        torch.autograd.graph.increment_version(u.param)
        finish_shadow_update(u.param, u.shadow)
        assert expert_shadow(u.param) is u.shadow


def test_static_plan_refresh_and_checkpoint_restore():
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "TRITON_INTERPRET": "1"}
    subprocess.run([sys.executable, __file__, "static"], check=True, env=env)


def _check_static_plan():
    updates = _updates()
    params = tuple(u.param for u in updates)
    opt = adam.AdamWBF16(
        [(str(i), p) for i, p in enumerate(params)], lr=0.0625, betas=(0.0, 0.0), eps=0.0, weight_decay=0.0
    )
    for u in updates:
        opt.state[u.param].update(step=0, exp_avg=u.tensors[2], exp_avg_sq=u.tensors[3])
    adam._tensors_per_launch = lambda device: 2

    # Exercise the production table serialization with CPU backing for pinned host and device tables.
    def acquire(staging, slot, count):
        return torch.empty((32 + 8 * adam._INDEX_ROWS) * count, dtype=torch.uint8), None

    adam._acquire_tables = acquire
    adam._upload_tables = lambda table, event, device, count: adam._table_views(table, count)
    chunk = adam._build_chunk_plan(True, updates, [0, 0], [0, 1])
    plan = adam._AdamStaticPlan((tuple(map(id, params)),), None, False, (chunk,), params, (), params)
    for skip in (False, True, False):
        before = [p.detach().clone() for p in params]
        assert opt._try_run_static_plan(plan, set(), False, lambda *_: torch.tensor(0.25), torch.tensor(skip))
        for old, u in zip(before, updates, strict=True):
            expected = old if skip else old - 0.0625 * u.param.grad.sign()
            assert torch.equal(u.param, expected)
            assert torch.equal(u.shadow, expected.bfloat16()) and expert_shadow(u.param) is u.shadow
    before_steps = [opt.state[p]["step"] for p in params]
    with torch.no_grad():
        params[0].add_(1)
    assert not opt._try_run_static_plan(plan, set(), False, lambda *_: None, None)
    assert [opt.state[p]["step"] for p in params] == before_steps
    assert expert_shadow(params[0]) is not updates[0].shadow


def test_hopper_adamw_emits_bf16_offline():
    kernel = adam._adam_bf16_sr_kernel
    sig = dict(
        zip(
            kernel.arg_names[:9],
            ("*fp32", "*bf16", "*fp32", "*fp32", "*i64", "*fp32", "i32", "*fp32", "*i1"),
            strict=True,
        )
    )
    constants = dict.fromkeys(kernel.arg_names[9:], True)
    constants.update(TABLE_SIZE=256, BLOCKS_PER_PROGRAM=8, BLOCK_SIZE=2048)
    sig.update(dict.fromkeys(constants, "constexpr"))
    asm = triton.compile(
        ASTSource(kernel, signature=sig, constexprs=constants),
        target=GPUTarget("cuda", 90, 32),
        options={"num_warps": 8},
    ).asm
    assert asm["cubin"] and ".target sm_90" in asm["ptx"]
    assert "cvt.rn.bf16.f32" in asm["ptx"]


if __name__ == "__main__" and len(sys.argv) == 2 and sys.argv[1] in ("static", "0", "1"):
    if sys.argv[1] == "static":
        _check_static_plan()
    else:
        _check_update(bool(int(sys.argv[1])))

    raise SystemExit(0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
