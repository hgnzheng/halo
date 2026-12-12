"""Exercise gradient presence, reduction precision and the once-per-step EP sweep."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from halo.distributed import grad_reduce
from halo.distributed.grad_reduce import build_replica_grad_buckets, reduce_grad
from halo.trainers.parallelism.grad_sync import GradientSyncMixin
from tests.common.gloo import run_gloo_ranks


def _worker(rank):
    for fp32 in (True, False):
        params = [
            torch.nn.Parameter(torch.zeros(4, 3, dtype=d))
            for d in (torch.float32, torch.bfloat16, torch.float32, torch.bfloat16)
        ]
        buckets = build_replica_grad_buckets(params, fp32=fp32)
        assert len(buckets) == (1 if fp32 else 2)
        for sparse in (False, True):
            want = []
            rng = torch.Generator().manual_seed(17 + rank)
            for i, p in enumerate(params):
                present = not sparse or i < 2 or (i == 2 and rank == 1)
                p.grad = torch.randn(3, 4, generator=rng, dtype=p.dtype).t() if present else None
                ref = p.grad.clone() if present else torch.zeros_like(p)
                reduce_grad(ref, divisor=2, fp32=fp32)
                want.append(None if sparse and i == 3 else ref)
            pointers = [p.grad.data_ptr() if p.grad is not None else None for p in params]
            with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as calls:
                for bucket in buckets:
                    bucket.average(dist.group.WORLD, 2)
                assert calls.call_count == len(buckets)
                for call, bucket in zip(calls.call_args_list, buckets, strict=True):
                    (buf,) = call.args
                    assert buf.ndim == 1 and buf.is_contiguous() and buf.dtype == bucket.dtype
                    assert buf.numel() == sum(bucket.sizes) + len(bucket.params)
            for p, ref, ptr in zip(params, want, pointers, strict=True):
                assert p.grad is None if ref is None else torch.equal(p.grad, ref)
                if ptr:
                    assert p.grad.data_ptr() == ptr and not p.grad.is_contiguous()


def test_rank_asymmetric_missing_gradients():
    run_gloo_ranks(_worker, 2)


def test_storage_cap(monkeypatch):
    params = [torch.nn.Parameter(torch.zeros(16, dtype=torch.bfloat16)), torch.nn.Parameter(torch.zeros(8))]
    monkeypatch.setattr(grad_reduce, "BUCKET_MAX_BYTES", 104)
    assert len(build_replica_grad_buckets(params, fp32=True)) == 1
    monkeypatch.setattr(grad_reduce, "BUCKET_MAX_BYTES", 103)
    assert len(build_replica_grad_buckets(params, fp32=True)) == 2
    monkeypatch.setattr(grad_reduce, "BUCKET_MAX_BYTES", 67)
    assert not build_replica_grad_buckets(params, fp32=True)
    assert not build_replica_grad_buckets([], fp32=False)


def test_full_replica_layout_fits_in_bounded_groups():
    widths = [256, 512, 512, 512, 1]
    params = [torch.nn.Parameter(torch.empty(w, 2048, device="meta")) for _ in range(40) for w in widths]
    buckets = build_replica_grad_buckets(params, fp32=True)
    assert len(buckets) == 3
    assert [id(p) for bucket in buckets for p in bucket.params] == list(map(id, params))
    assert all((sum(b.sizes) + len(b.params)) * b.dtype.itemsize <= grad_reduce.BUCKET_MAX_BYTES for b in buckets)


@pytest.mark.parametrize("defer", [True, False])
def test_sweep_owns_only_replicas_once(monkeypatch, defer):
    monkeypatch.setenv("HALO_OPT_HF_FLAT_REPLICA_GRADS", "1")
    group = object()
    ep = SimpleNamespace(
        ep_size=8,
        stage_world_size=8,
        expert_tp_size=1,
        has_grad_sync_peers=True,
        uses_backward_grad_hooks=True,
        runs_post_backward_sweep=True,
        sweep_reduces_across_replicas=False,
        fp32_grad_reduce=True,
        dp_scope_group=group,
    )
    model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(16)) for _ in range(5)])
    router, shared, expert, frozen, fsdp = model
    frozen.requires_grad_(False)
    layer = SimpleNamespace(_dp_averaged_named_params=lambda: [("r", router), ("s", shared), ("f", frozen)])
    host = SimpleNamespace(
        state=SimpleNamespace(global_step=0),
        _ep_config=ep,
        _top_level_model=lambda: model,
        _ep_layers=lambda: [layer, layer],
        _get_sharded_expert_param_ids=lambda: {id(expert)},
    )
    calls = []

    def reduce(buf, **kwargs):
        assert kwargs == {"group": group, "op": dist.ReduceOp.SUM}
        assert buf.numel() == 34
        calls.append(buf.numel())
        buf.mul_(4)

    monkeypatch.setattr(dist, "all_reduce", reduce)
    deferred = []
    opt = SimpleNamespace(defer_expert_grad_divisor=lambda ids, d: deferred.append((ids, d)))
    for step in (1, 2):
        host.state.global_step = step
        for p in model:
            p.grad = torch.full_like(p, 8.0 * step)
        if defer:
            assert GradientSyncMixin._try_defer_expert_grad_sweep(host, opt) == 8
            assert deferred[-1] == ({id(expert)}, 8)
        else:
            GradientSyncMixin._run_deferred_grad_sweep(host)
        assert (router.grad == 4 * step).all() and (shared.grad == 4 * step).all()
        assert (fsdp.grad == 8 * step).all() and (frozen.grad == 8 * step).all()
        assert (expert.grad == (8 if defer else 1) * step).all()
        with pytest.raises(RuntimeError, match="ran twice"):
            GradientSyncMixin._run_deferred_grad_sweep(host)
        assert len(calls) == step


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
