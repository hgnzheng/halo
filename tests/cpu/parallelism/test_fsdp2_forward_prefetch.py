#!/usr/bin/env python
"""GPT-OSS's FSDP2 units start the next unit's all-gather from their own pre-forward. On gloo ranks the chain links
the embedding group to every unit in order, issues the same collectives, and trains bit for bit as the wrap without
it; another family and FULL_SHARD get no chain, and UpdatePipeline's root wait still runs ahead of every all-gather."""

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
from halo.optimizers.pipelined_update import UpdatePipeline
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

WORLD = 4
VOCAB = 128
STEPS = 3
LR = 0.05
FAMILIES = {"gpt_oss": TINY_MOE_FAMILIES["gpt_oss"], "qwen3": TINY_DENSE_FAMILIES["qwen3"]}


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


def _check_pipelined_order() -> dict:
    """UpdatePipeline prepends its root waiter after FSDP2 wrapping, so unit 0 waits before any all-gather."""
    torch.manual_seed(0)
    model = tiny_family_model(FAMILIES["gpt_oss"], overrides={"vocab_size": VOCAB})
    model.train()
    mesh = init_device_mesh("cpu", (WORLD,))
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet())
    params = [p for p in model.parameters() if p.requires_grad]
    events = []

    class _FakeStream:
        def wait_event(self, event):
            events.append(("wait_unit", event))

    pipeline = UpdatePipeline(model, params)
    # Every FSDP2-sharded parameter must land in unit 0, guarded by the root forward pre-hook.
    all_dtensors_in_unit0 = all(pipeline.unit_of(p) == 0 for p in params if isinstance(p, DTensor))
    pipeline.pending[0] = "unit0_event"

    real_gather = _fsdp_param_group.foreach_all_gather

    def tracked_gather(fsdp_params, *args, **kwargs):
        events.append(("all_gather", fsdp_params[0]._param_fqn))
        return real_gather(fsdp_params, *args, **kwargs)

    with (
        patch.object(_fsdp_param_group, "foreach_all_gather", tracked_gather),
        patch("torch.cuda.is_current_stream_capturing", return_value=False),
        patch("torch.cuda.current_stream", return_value=_FakeStream()),
    ):
        ids = torch.zeros((1, 8), dtype=torch.long)
        with torch.no_grad():
            model(input_ids=ids)

    # Also confirm FULL_SHARD (reshard_after_forward=True) attaches no forward prefetch links.
    full_shard_model = tiny_family_model(FAMILIES["gpt_oss"], overrides={"vocab_size": VOCAB})
    apply_fsdp2_per_layer(full_shard_model, mesh, policy, True, IdentityParamSet())
    return {
        "all_dtensors_in_unit0": all_dtensors_in_unit0,
        "first_event": events[0] if events else None,
        "gather_count": sum(1 for kind, _ in events if kind == "all_gather"),
        "full_shard_links": _links(full_shard_model),
    }


def _worker(rank: int, out: str) -> None:
    results = {}
    for family in FAMILIES:
        for gc in ("off", "reentrant"):
            for chained in (True, False):
                results[f"{family}-{gc}-{chained}"] = _train(family, gc, chained)
    results["pipelined_order"] = _check_pipelined_order()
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


def test_gpt_oss_units_prefetch_the_next_unit_in_order(runs):
    for rank_runs in runs:
        links = rank_runs["gpt_oss-reentrant-True"]["links"]
        # Eight decoder blocks in units of two, behind the backbone's embedding group.
        assert links == [
            ["model", "model.layers.0"],
            ["model.layers.0", "model.layers.2"],
            ["model.layers.2", "model.layers.4"],
            ["model.layers.4", "model.layers.6"],
        ]


def test_another_family_keeps_its_wrap(runs):
    for rank_runs in runs:
        assert rank_runs["qwen3-reentrant-True"]["links"] == []
        assert rank_runs["qwen3-reentrant-True"] == rank_runs["qwen3-reentrant-False"]


@pytest.mark.parametrize("gc", ("off", "reentrant"))
def test_the_chain_trains_bit_for_bit_with_the_same_collectives(runs, gc):
    for rank_runs in runs:
        chained, plain = rank_runs[f"gpt_oss-{gc}-True"], rank_runs[f"gpt_oss-{gc}-False"]
        assert all(any(grads) for grads in chained["grads"])
        for key in ("loss", "grads", "weights", "gathers"):
            assert chained[key] == plain[key], key
        assert len(chained["gathers"][0]) > 4


def test_pipelined_root_wait_precedes_every_all_gather_and_full_shard_skips_prefetch(runs):
    for rank_runs in runs:
        order = rank_runs["pipelined_order"]
        assert order["all_dtensors_in_unit0"] is True
        assert order["first_event"] == ["wait_unit", "unit0_event"]
        assert order["gather_count"] > 4
        assert order["full_shard_links"] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
