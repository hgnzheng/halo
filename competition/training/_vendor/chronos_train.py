"""Standalone Halo 1.3.0 training runner for native masked SFT and grouped DAPO."""

from __future__ import annotations

import json
import os
import random
import tempfile
from pathlib import Path

LIMIT = 12288
RANKS = 8
G4 = "ft-gemma-gemma4"
MED = "ft-gemma-medgemma2"
PAIRS = "chronos_v4_grpo_offline_pairs.jsonl"


def track(key):
    return "ft-gemma" if key in (G4, MED) else key


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_bytes())


def rows(path):
    with Path(path).open("rb") as f:
        yield from map(json.loads, f)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False, default=str)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    Path(f.name).replace(path)


def local_environment():
    from chronos_halo_env import ChronosRewindEnvironment
    from three_way_env import extend

    return extend(ChronosRewindEnvironment)


def local_factory(config):
    return local_environment()(**config)


def install_local():
    from halo.environments.registry import register_environment

    register_environment("chronos_rewind", local_factory, override=True)


def masked_batch(items):
    import torch

    (item,) = items
    ids = torch.tensor([item["input_ids"]], dtype=torch.long)
    labels = torch.tensor([item["labels"]], dtype=torch.long)
    require(
        ids.shape == labels.shape and ids.shape[1] <= LIMIT and (labels != -100).any(),
        "invalid supervised row",
    )
    return dict(
        input_ids=ids,
        labels=labels,
        attention_mask=torch.ones_like(ids),
        loss_weight=torch.tensor(item["loss_weight"], dtype=torch.float32),
    )


def bind_sft(script, folder, key):
    from datasets import Dataset

    native = Path(folder) / "native" / key / "sft.jsonl"

    def load(*args, **kwargs):
        ds = Dataset.from_list(list(rows(native)))
        return ({"train": ds}, False), False

    script.load_script_datasets = load
    script._prepare_text_data = lambda ds, *a, **kw: (ds["train"], None, None, masked_batch)
    cls = script.DistributedSFTTrainer
    original = cls.compute_loss

    def weighted(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weight = inputs.pop("loss_weight")
        loss, out = original(
            self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        loss = weight * loss
        return (loss, out) if return_outputs else loss

    cls.compute_loss = weighted
    if track(key) == "ft-gemma":
        from chronos_halo_env import freeze_medgemma_router

        optimizer = cls.create_optimizer

        def protected(self, *args, **kwargs):
            freeze_medgemma_router(self.model)
            result = optimizer(self, *args, **kwargs)
            freeze_medgemma_router(self.model, self.optimizer)
            return result

        cls.create_optimizer = protected


def offline_groups(folder, key):
    iterator = iter(rows(Path(folder) / "native" / key / "offline.jsonl"))
    for index, pair in enumerate(rows(Path(folder) / PAIRS)):
        seq = [next(iterator), next(iterator)]
        require(
            pair["same_prompt"]
            and all(
                (r["id"], r["group_id"], r["draw"]) == (pair["id"], index, j)
                and len(r["assistant_spans"]) == sum(pair["loss_masks"][j])
                for j, r in enumerate(seq)
            ),
            "misaligned contrasts",
        )
        yield dict(
            seqs=seq,
            curriculum_weight=pair["curriculum_weight"],
            rewards=pair["rewards"],
            counts=[len(r["assistant_spans"]) for r in seq],
        )
    require(next(iterator, None) is None, "unpaired completion")


def objective(group, now, ref):
    import frontier_grpo_objective as ar

    options = {}
    if "turns" in group:
        options.update(
            turns=group["turns"],
            valid=group["valid"],
            geo=(0.95, 1.05),
            veto_min=1e-4,
            opsm_delta=0.04,
            breaker=0.4,
        )
    return ar._ragged(
        now, ref, group["counts"], group["rewards"], mode="dapo", low=0.20, high=0.28, **options
    )


def logps(model, seq, device):
    import torch

    ids = torch.tensor(seq["input_ids"], device=device, dtype=torch.long)
    spans = seq["assistant_spans"]
    require(0 < len(ids) <= LIMIT and all(0 < lo < hi <= len(ids) for lo, hi in spans), "bad action span")
    indices = torch.cat([torch.arange(lo, hi, device=device) for lo, hi in spans])
    logits = model(input_ids=ids[None], use_cache=False, logits_to_keep=indices - 1).logits[0]
    require(len(logits) == len(indices), "model ignored logit positions")
    p = -torch.nn.functional.cross_entropy(logits.float(), ids[indices], reduction="none")
    return list(p.split([hi - lo for lo, hi in spans]))


def align_groups(groups, rank, world, seed):
    """All ranks enter the same FSDP/EP forwards, including the short last batch."""
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    for start in range(0, len(order), world):
        batch = order[start : start + world]
        width = max(len(groups[i]["seqs"]) for i in batch)
        if not width:
            continue
        index = batch[rank] if rank < len(batch) else batch[0]
        yield index, rank < len(batch), width


def update_groups(trainer, groups, online):
    import torch
    import torch.distributed as dist
    from halo.distributed.expert_parallel.deepep.backends import free_retired_ep_buffers

    model = trainer.model
    rank, world = dist.get_rank(), dist.get_world_size()
    require(world == RANKS and groups, "expected eight distributed ranks and nonempty groups")
    device = trainer.args.device
    trainer.create_optimizer()
    opt = trainer.optimizer
    model.train()
    plan = list(align_groups(groups, rank, world, 42))
    filler = next(s for g in groups for s in g["seqs"])

    def sequences(g, width):
        return g["seqs"] + [filler] * (width - len(g["seqs"]))

    def scores(g, width):
        vals = []
        with torch.no_grad():
            for i, s in enumerate(sequences(g, width)):
                p = logps(model, s, device)
                if i < len(g["seqs"]):
                    vals.extend(p)
        return vals

    if not online:
        for idx, real, width in plan:
            g = groups[idx]
            g["old"] = [p.cpu() for p in scores(g, width)]
    steps = 0
    for idx, real, width in plan:
        g = groups[idx]
        opt.zero_grad(set_to_none=True)
        now = [x.requires_grad_() for x in scores(g, width)]
        old = [torch.as_tensor(x, device=device, dtype=torch.float32) for x in g["old"]]
        result = objective(g, now, old) if real and now else None
        use = result is not None and not result.skip_update
        active = torch.tensor(int(use), device=device)
        dist.all_reduce(active)
        if active.item() == 0:
            continue
        gradients = iter(
            torch.autograd.grad(result.loss * g.get("curriculum_weight", 1.0), now) if use else ()
        )
        for i, s in enumerate(sequences(g, width)):
            lp = logps(model, s, device)
            grads = [
                next(gradients) * world / active if use and i < len(g["seqs"]) else torch.zeros_like(x)
                for x in lp
            ]
            torch.autograd.backward(lp, grads)
            trainer._finish_fsdp2_backward(model)
        free_retired_ep_buffers()
        require(next(gradients, None) is None, "unused gradient")
        norm = trainer.accelerator.clip_grad_norm_(model.parameters(), 1.0)
        require(torch.isfinite(norm).item(), "nonfinite distributed gradient norm")
        opt.step()
        steps += 1
        trainer.state.global_step = steps
    require(steps > 0, "no valid policy update")
    return steps
