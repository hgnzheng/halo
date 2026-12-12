"""Exercise real paired FSDP2 units on a CPU DP × TP mesh, including the next forward after Adam."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_glimmer import modeling_muse_glimmer as muse

from halo.distributed.fsdp import _configure_muse_prefetch, _install_unit_hooks
from halo.distributed.tensor_parallel.local_linears import shard_linear
from halo.distributed.tensor_parallel.muse_glimmer import decoder, residency
from halo.distributed.tensor_parallel.muse_glimmer.checkpoint_budget import ReplayBudget, apply_retention
from halo.distributed.tensor_parallel.muse_glimmer.residency import Allocation, Prices, ResidencyProbe, set_residency
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.adaptive_plan import compute_rank_min_budget

GIB = 1 << 30
DEVICES = {"H100": 80, "H200": 141, "B200": 180, "B300": 288, "RTX6000PRO": 96}


def test_suffix_and_graph_tradeoff():
    costs = Prices(((6, 7), (6, 3)), (3, 2, 2, 2))
    assert costs.allocate(12, 3, 1) == Allocation(2, 1, 6, 12)
    assert ReplayBudget(12, 3, 3, 2, costs).allocation(4) == Allocation(0, 1, 6, 7)
    assert ReplayBudget(12, 7, 3, 2, costs).allocation(4) == Allocation(0)
    assert Prices(((6, 0),), (1,)).allocate(12, 3, 1) == Allocation(1, 0, 0, 1)
    # A high-value first layer cannot be bought without its successor.
    assert Prices(((6, 1), (4, 100)), (4, 3)).allocate(7, 3, 1) == Allocation(2, 0, 0, 7)


def _norm(x, weight=None, *, eps, weight_offset=0.0):
    z = x.float()
    z = z * (z.square().mean(-1, keepdim=True) + eps).rsqrt()
    if weight is not None:
        z = z * (weight.float() + weight_offset)
    return z.to(x.dtype)


def _build(mesh):
    torch.manual_seed(17)
    cfg = muse.MuseGlimmerTextConfig(
        vocab_size=32,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=96,
        head_dim=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=4,
        layer_types=["full_attention"] * 4,
        layer_rope_theta=[0.0] * 4,
    )
    cfg._attn_implementation = "flash_attention_2"
    layers = torch.nn.Sequential(*(muse.MuseGlimmerTextDecoderLayer(cfg, i) for i in range(4))).bfloat16()
    for layer in layers:
        layer.mlp._fp8_columns = False
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        for i, linear in enumerate(decoder.projections(layer)):
            shard_linear(linear, "colwise" if i < 6 else "rowwise", mesh["tp"])
    text = SimpleNamespace(config=cfg, layers=layers)
    assert decoder.install_decoder(text, mesh["tp"], _norm, 0)
    cfg._attn_implementation = "eager"
    model = SimpleNamespace(model=SimpleNamespace(language_model=text), _muse_residency=True)
    units = [[0, 1], [2, 3]]
    for unit in units:
        modules = [layers[i] for i in unit]
        fully_shard(
            modules,
            mesh=mesh["dp"],
            reshard_after_forward=False,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        )
        _install_unit_hooks(modules)
    _configure_muse_prefetch(model, None, layers, units, [[] for _ in layers])
    fully_shard(layers, mesh=mesh["dp"], reshard_after_forward=False)
    return model


class _Event:
    cuda_event = 0

    def __init__(self, enable_timing=True):
        pass

    def record(self):
        self.cuda_event = 1

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        assert self.cuda_event and other.cuda_event
        return 0.1


def _run(mesh, count, kept=0):
    model = _build(mesh)
    layers = model.model.language_model.layers
    names, params = zip(*layers.named_parameters(), strict=True)
    opt = AdamWBF16([{"params": list(params), "param_names": list(names)}], use_triton=False)
    trace = []
    set_residency(model, count)
    apply_retention(layers, kept)
    for step in range(2):
        opt.zero_grad()
        for micro in range(2):
            # Compare individual reductions as well as accumulated gradients.
            torch.manual_seed(123 + 10 * step + micro + 100 * mesh["dp"].get_local_rank())
            x = torch.randn(1, 5, 64, dtype=torch.bfloat16, requires_grad=True)
            probe = ResidencyProbe(model) if count == step == micro == 0 else None
            with (
                torch.utils.checkpoint.set_checkpoint_early_stop(False),
                patch.object(dist, "all_gather_into_tensor", wraps=dist.all_gather_into_tensor) as gather,
                patch.object(dist, "reduce_scatter_tensor", wraps=dist.reduce_scatter_tensor) as reduce,
            ):
                y = layers(x)
                assert gather.call_count == 2
                for i, layer in enumerate(layers):
                    assert (layer.self_attn.q_proj.weight.device_mesh.ndim == 1) == (i >= 4 - count * 2)
                y.backward(torch.randn_like(y))
                assert gather.call_count == 4 - count
                assert reduce.call_count == 2
            if probe:
                eager, graph = probe.prices(False)
                probe.remove()
                assert eager == graph and len(eager.weights) == 2
                assert all(size > 0 and t == 100 for size, t in eager.weights)
            assert all(p is q for p, q in zip(params, layers.parameters(), strict=True))
            trace.extend([y.detach(), x.grad, *(p.grad.to_local().clone() for p in params)])
        # Count each TP-replicated norm just once, and clip through the optimizer.
        total = torch.zeros(())
        for p in params:
            grad = p.grad.to_local()
            if p.device_mesh.ndim == 1:
                dist.all_reduce(grad, group=mesh["tp"].get_group())
                grad.div_(2)
                if mesh["tp"].get_local_rank():
                    continue
            total += grad.float().square().sum()
        dist.all_reduce(total)
        assert total > 1
        opt.defer_grad_norm(total.sqrt(), 1.0)
        old = params[0].to_local().clone()
        opt.step()
        assert not torch.equal(params[0].to_local(), old)
        trace.append(total)
        for p in params:
            assert opt.state[p]["step"] == step + 1
            trace.extend(t.to_local().clone() for t in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]))
    return trace


def _worker(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=4)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))

        def down(g, u, w):
            return torch.nn.functional.linear(torch.nn.functional.silu(g) * u, w)

        with patch.object(decoder.GatedDown, "apply", down), patch.object(residency, "_event", _Event):
            reference = _run(mesh, 0)
            for name, size in DEVICES.items():
                budget = compute_rank_min_budget((size - 63 - rank) * GIB, size * GIB)
                assert budget == (size - 66) * GIB - (size * GIB + 9) // 10
                costs = Prices(((6 * GIB, 100), (6 * GIB, 70)), (10,) * 4)
                choice = ReplayBudget(budget, 0, GIB, 1, costs).allocation(4)
                assert choice.units == (1 if size == 80 else 2)
                actual = _run(mesh, choice.units, choice.layers)
                for a, b in zip(reference, actual, strict=True):
                    assert torch.equal(
                        a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8)
                    ), name
                if rank == 0:
                    print(name, choice, len(actual), "bitwise comparisons per rank", flush=True)
    finally:
        dist.destroy_process_group()


def test_paired_residency(tmp_path):
    torch.multiprocessing.start_processes(_worker, (str(tmp_path / "group"),), nprocs=4, start_method="fork")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
