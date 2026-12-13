#!/usr/bin/env python
"""Nemotron-H's FSDP2 units start the next unit's all-gather from their own pre-forward. On gloo ranks the chain links
the embedding group to every unit in order, issues the same collectives, and trains bit for bit as the wrap without
it; another family gets no chain."""

import hashlib
import json
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.tensor import DTensor

from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, fsdp2_modules, mixed_precision_policy
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

WORLD = 4
VOCAB = 128
STEPS = 3
LR = 0.05
FAMILIES = {"nemotron_h": TINY_MOE_FAMILIES["nemotron_h"], "qwen3": TINY_DENSE_FAMILIES["qwen3"]}


def _digest(tensor: torch.Tensor) -> str:
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _links(model: nn.Module) -> list[list[str]]:
    """Each group's prefetch targets, by the first module of the group that issues them and of the one gathered."""
    names = {}
    for name, module in model.named_modules():
        if isinstance(module, FSDPModule):
            names.setdefault(id(module._get_fsdp_state()), name)
    return [
        [names[id(module._get_fsdp_state())], names[id(target)]]
        for module in fsdp2_modules(model)
        for target in module._get_fsdp_state()._states_to_forward_prefetch
        if names[id(module._get_fsdp_state())] == next(n for n, m in model.named_modules() if m is module)
    ]


def _train(family: str, gc: str, chained: bool) -> dict:
    torch.manual_seed(0)
    model = tiny_family_model(FAMILIES[family], overrides={"vocab_size": VOCAB})
    model.train()
    if gc != "off":
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": gc == "reentrant"})
    mesh = init_device_mesh("cpu", (WORLD,))
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet())
    record = {"links": _links(model), "loss": [], "grads": [], "weights": [], "gathers": []}
    if not chained:
        for module in fsdp2_modules(model):
            module._get_fsdp_state()._states_to_forward_prefetch = []
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR)
    groups = fsdp.fsdp2_param_groups(model)
    gathers = []
    real_gather = _fsdp_param_group.foreach_all_gather

    def foreach_all_gather(fsdp_params, *args, **kwargs):
        gathers.append(fsdp_params[0]._param_fqn)
        return real_gather(fsdp_params, *args, **kwargs)

    rank = dist.get_rank()
    with patch.object(_fsdp_param_group, "foreach_all_gather", foreach_all_gather):
        for step in range(STEPS):
            generator = torch.Generator().manual_seed(100 * step + rank)
            ids = torch.randint(0, VOCAB, (2, 24), generator=generator)
            logits = model(input_ids=ids).logits.float()
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
            loss.backward()
            fsdp.complete_fsdp2_post_backward(groups)
            fsdp.reject_unfinished_fsdp2_backward(groups)
            record["loss"].append(loss.item().hex())
            record["grads"].append([_digest(p.grad) if p.grad is not None else None for p in params])
            optimizer.step()
            model.zero_grad()
            record["weights"].append([_digest(p) for p in params])
            record["gathers"].append(sorted(gathers))
            gathers.clear()
    return record


def _worker(rank: int, out: str) -> None:
    results = {}
    for family in FAMILIES:
        for gc in ("off", "reentrant"):
            for chained in (True, False):
                results[f"{family}-{gc}-{chained}"] = _train(family, gc, chained)
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("prefetch") / "record")
    run_gloo_ranks(_worker, WORLD, out)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def test_nemotron_units_prefetch_the_next_unit_in_order(runs):
    for rank_runs in runs:
        links = rank_runs["nemotron_h-reentrant-True"]["links"]
        # Six blocks in units of two, behind the backbone's embedding group.
        assert links == [
            ["model", "model.layers.0"],
            ["model.layers.0", "model.layers.2"],
            ["model.layers.2", "model.layers.4"],
        ]


def test_another_family_keeps_its_wrap(runs):
    for rank_runs in runs:
        assert rank_runs["qwen3-reentrant-True"]["links"] == []
        assert rank_runs["qwen3-reentrant-True"] == rank_runs["qwen3-reentrant-False"]


@pytest.mark.parametrize("gc", ("off", "reentrant"))
def test_the_chain_trains_bit_for_bit_with_the_same_collectives(runs, gc):
    for rank_runs in runs:
        chained, plain = rank_runs[f"nemotron_h-{gc}-True"], rank_runs[f"nemotron_h-{gc}-False"]
        assert all(any(grads) for grads in chained["grads"])
        for key in ("loss", "grads", "weights", "gathers"):
            assert chained[key] == plain[key], key
        assert len(chained["gathers"][0]) > 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
