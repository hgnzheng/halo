"""Halo ranks, immutable evidence preparation and CPU weight operations."""

import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
if _VENDOR_DIR.is_dir() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

WORK = Path(os.environ.get("TRAINING_OUT_DIR", "/out"))
BASE = Path(os.environ.get("TRAINING_MODEL_DIR", "/model"))
SCRATCH = Path(os.environ.get("TRAINING_SCRATCH_DIR", "/scratch"))
GROUPS_FILE = Path(os.environ.get("TRAINING_GROUPS_FILE", "/groups.json"))
ORIGINAL_DIR = Path(os.environ.get("TRAINING_ORIGINAL_DIR", "/original"))
ADAPTER_DIR = Path(os.environ.get("TRAINING_ADAPTER_DIR", "/adapter"))
PARENTS_ROOT = Path(os.environ.get("TRAINING_PARENTS_ROOT", "/"))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def runtime():
    """Resolve training data root and bundled runtime helpers cleanly."""
    default = Path(__file__).resolve().parent / "data"
    root = Path(os.environ.get("TRAINING_DATA_DIR", default)).resolve()
    if (root / "phase2_runtime.py").is_file():
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
    elif _VENDOR_DIR.is_dir():
        if str(_VENDOR_DIR) not in sys.path:
            sys.path.insert(0, str(_VENDOR_DIR))
    import phase2_runtime as rt

    active_root = root if (root / "jobs.json").is_file() else _VENDOR_DIR
    if not (active_root / "jobs.json").is_file():
        raise FileNotFoundError("Supply jobs.json under TRAINING_DATA_DIR or _vendor/")
    if hasattr(rt, "set_root"):
        rt.set_root(active_root)
    need(rt.ROOT == active_root, "unexpected training runtime")
    return rt


def config(track, stage, groups=0):
    rt = runtime()
    job = rt.read(rt.ROOT / "jobs.json")[track]
    # The online pass consumes sampled tokens and behavior log probabilities.
    # Use the same Halo model/optimizer shell as the paired worker.
    path = job["yaml"]["sft"] if stage == "sft" else job["offline"]["yaml_800"]
    cfg = yaml.safe_load((rt.ROOT / path).read_bytes())
    if stage == "sft":
        recipe = Path(__file__).with_name("sft.yaml")
        need(cfg == yaml.safe_load(recipe.read_bytes()), "supervised recipe mismatch")
    cfg.update(
        model_name_or_path=str(BASE),
        model_revision=None,
        output_dir=str(WORK / "checkpoints"),
        dataset=[str(rt.ROOT / cfg["dataset"][0])],
        gradient_checkpointing=bool(cfg.get("activation_checkpointing", True)),
        gradient_checkpointing_kwargs=dict(cfg.get("activation_checkpointing_kwargs") or {"use_reentrant": False}),
        fsdp_reshard_after_forward=True,
    )
    if track == "ft-gemma":
        # Even with EP=1, Halo requires reentrancy for routed experts.
        cfg.pop("activation_checkpointing", None)
        cfg.pop("activation_checkpointing_kwargs", None)
        cfg.update(gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": True},
                   use_grouped_gemm=True, fsdp_shard_ep1_experts=True, use_liger_kernel=False)
    if stage in ("online1", "online2"):
        g = yaml.safe_load((rt.ROOT / job["yaml"]["grpo"]).read_bytes())
        need(
            g["num_generations"] == 4
            and g["loss_type"] == "dapo"
            and g["environment_kwargs"]["freeze_router"] == (track == "ft-gemma"),
            "online settings",
        )
        cfg.update(
            max_steps=math.ceil(groups / 8),
            learning_rate=g["learning_rate"],
            dataset=[str(GROUPS_FILE)],
            max_length=g["max_train_row_tokens"],
        )
    else:
        need(stage in ("sft", "offline"), "training stage")
    return cfg


def contexts(dest):
    rt = runtime()
    rt.dependencies()
    import ek_halo
    data = list(ek_halo.contexts())
    need(len(data) == len({r["endpoint_id"] for r in data}) == 300, "online inventory")
    for r, source in zip(data, rt.rows(rt.ROOT / "rollout_train.jsonl"), strict=True):
        need(
            r["messages"][0] == source["prompt"][0]
            and r["endpoint_id"] == source["endpoint_id"]
            and r["answer"] == source["answer"]
            and r["ledger"].startswith("<" "evidence_ledger>")
            and r["ledger"] in r["messages"][-1]["content"],
            "evidence mismatch",
        )
    dest.write_text(json.dumps(data, allow_nan=False))


def router_snapshot(model):
    """Read local shards on each rank without a gather or a dtype conversion."""
    result = {}
    for name, param in model.named_parameters():
        if ".router." in name:
            need(not param.requires_grad and param.grad is None, "router participates in backward")
            x = param.detach()
            x = x.to_local() if hasattr(x, "to_local") else x
            result[name] = x.contiguous().cpu().clone()
    need(len(result) == 90, "router shard inventory")
    return result


def verify_routers(model, before):
    import torch

    after = router_snapshot(model)
    need(before.keys() == after.keys() and all(
        a.shape == after[k].shape and a.dtype == after[k].dtype
        and torch.equal(a.reshape(-1).view(torch.uint8), after[k].reshape(-1).view(torch.uint8))
        for k, a in before.items()
    ), "router shard bytes changed")


HEAD_ROWS = 64


def grouped_logps(trainer):
    """Project only assistant targets inside the FSDP forward, in bounded row chunks."""
    import torch
    from halo.trainers.hidden_state_forward import HiddenStateForwardMixin
    from halo.trainers.head_projection import resolve_output_embedding
    from halo.models.introspection.unwrapping import base_transformers_model

    path = HiddenStateForwardMixin()
    inner = trainer.accelerator.unwrap_model(trainer.model)
    base = base_transformers_model(inner)
    transform = path._head_transform(base)
    need(transform.softcap == 30.0, "unexpected Gemma logit cap")
    embedding = resolve_output_embedding(base, transform)

    def score(ids, positions):
        head = embedding.projector()
        hidden = path._backbone_hidden_state(inner, ids[None], None, ids.numel() - 1)
        inputs = head.head_inputs_at(hidden, positions - 1)
        # Preserve Gemma's projection dtype, softcap and eager reduction order.
        # Recompute one chunk in backward so autograd never retains all logits.
        from torch.utils.checkpoint import checkpoint
        need(len(inputs) == 1 and not head.weight.requires_grad, "expected a frozen output head")

        def tile(x, labels):
            logits = head.project(x).float()
            return logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)

        chunks = []
        for x, labels in zip(inputs[0].split(HEAD_ROWS), ids[positions].split(HEAD_ROWS), strict=True):
            if torch.is_grad_enabled() and x.requires_grad:
                chunks.append(checkpoint(tile, x, labels, use_reentrant=True, preserve_rng_state=False))
            else:
                chunks.append(tile(x, labels))
        return torch.cat(chunks)

    def logps(model, seq, device):
        ids = torch.tensor(seq["input_ids"], device=device, dtype=torch.long)
        spans = seq["assistant_spans"]
        need(0 < ids.numel() <= 12288 and spans
             and all(0 < lo < hi <= ids.numel() for lo, hi in spans), "bad action span")
        positions = torch.cat([torch.arange(lo, hi, device=device) for lo, hi in spans])
        values = path._chunked_forward_redirection(model, inner, score, ids, positions)
        return list(values.split([hi - lo for lo, hi in spans]))
    return logps


def replay_update(runner, trainer, groups):
    # The runner's offline branch snapshots every local group before step 1.
    # Keep the original groups immutable, including the sampled probabilities.
    return runner.update_groups(trainer, [dict(g) for g in groups], online=False)


def train(track, stage):
    need(
        os.getenv("EQ_ALLOCATED") == "8"
        and os.getenv("WORLD_SIZE") == "8"
        and os.environ["MASTER_ADDR"] == "127.0.0.1",
        "training allocation",
    )
    rt = runtime()
    runner = rt.bind()
    from scripts.training import sft
    from halo.runtime.collectives import barrier
    from halo.runtime.ranks import is_global_main_process
    from chronos_halo_env import freeze_medgemma_router

    job = rt.read(rt.ROOT / "jobs.json")[track]
    key = job["native_key"]
    online = stage.startswith("online")
    groups = rt.read(GROUPS_FILE) if online else []
    if online:
        need(0 < len(groups) <= 300 and all(g["counts"] == [1] * 4 for g in groups), "online group size")
    if stage == "offline":
        groups = list(rt.selected(rt.ROOT, key, 800))
        need(len(groups) == 800, "pair count")
    cfg = config(track, stage, len(groups))
    local = SCRATCH / ("rank-" + os.environ["RANK"] + ".yaml")
    local.write_text(yaml.safe_dump(cfg))
    sys.argv = [sys.argv[0], str(local)]
    runner.bind_sft(sft, rt.ROOT, key)
    native = sft.run_trainer

    def run(trainer, context, **kw):
        def check(opt=None):
            if track == "ft-gemma":
                need(freeze_medgemma_router(trainer.model, opt) == 90, "router guard")

        check()
        before = router_snapshot(trainer.model) if track == "ft-gemma" else {}
        if not trainer.model.is_gradient_checkpointing and (
            getattr(trainer.args, "activation_checkpointing", False)
            or getattr(trainer.args, "gradient_checkpointing", False)
        ):
            # Trainer.train() enables activation checkpointing at entry; replay_update bypasses train().
            gc_kwargs = dict(
                getattr(trainer.args, "activation_checkpointing_kwargs", None)
                or getattr(trainer.args, "gradient_checkpointing_kwargs", None)
                or {}
            )
            every_n = gc_kwargs.pop("every_n_layers", 1)
            offload = gc_kwargs.pop("offload", False)
            if hasattr(trainer.model, "activation_checkpointing_enable"):
                trainer.model.activation_checkpointing_enable(
                    activation_checkpointing_kwargs=gc_kwargs or None,
                    every_n_layers=every_n,
                    offload=offload,
                )
            else:
                trainer.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gc_kwargs or None,
                    every_n_layers=every_n,
                    offload=offload,
                )
        if stage != "sft":
            need(trainer.model.is_gradient_checkpointing, "activation checkpointing not enabled for replay")
        if track == "ft-gemma":
            need(trainer.model.is_gradient_checkpointing
                 and trainer.args.gradient_checkpointing_kwargs["use_reentrant"] is True
                 and trainer.parallelism_config.fsdp_reshard_after_forward
                 and not trainer.args.use_liger_kernel, "Gemma memory policy")
            if stage != "sft":
                runner.logps = grouped_logps(trainer)
        if stage == "sft":
            native(trainer, context, **kw)
            steps = trainer.state.global_step
        else:
            # vLLM masks the logits before returning even raw_logprobs.
            # Recompute the frozen parent on the same unrestricted vocabulary
            # as the update. Preserve the constrained trace in groups.json.
            steps = replay_update(runner, trainer, groups)
        need(steps == cfg["max_steps"] and steps > 0, "short training pass")
        check(trainer.optimizer)
        if before:
            verify_routers(trainer.model, before)
        trainer.save_model(str(WORK / "adapter"))
        barrier()
        if is_global_main_process():
            runner.save(
                WORK / "updates.json",
                dict(
                    stage=stage,
                    steps=steps,
                    groups=len(groups),
                    reference="parent_unmasked" if groups else None,
                    router_tensors=90 if track == "ft-gemma" else 0,
                    router_in_optimizer=0,
                    unchanged_router_shards=len(before),
                ),
            )
        if groups:
            trainer.cleanup_ep()

    sft.run_trainer = run
    sft.with_distributed_teardown(sft.main)()


def delta(state, spec):
    """Resolve the optional attention wrapper to the on-disk Hugging Face name."""
    factors = {}
    for name, t in state.items():
        match = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight", name)
        need(
            match and re.fullmatch(spec["target_modules"], match[1]) and ".router." not in name,
            "unexpected low-rank target",
        )
        key = match[1].replace(".original_attention.", ".") + ".weight"
        pair = factors.setdefault(key, {})
        need(match[2] not in pair, "duplicate adapter tensor")
        pair[match[2]] = t
    need(
        len(factors) == spec["modules"] and all(set(v) == {"A", "B"} for v in factors.values()),
        "adapter coverage",
    )
    return factors


def apply_delta(t, pair, spec):
    import torch

    a, b = pair["A"], pair["B"]
    need(a.shape == (spec["r"], t.shape[1]) and b.shape == (t.shape[0], spec["r"]), "rank mismatch")
    merged = torch.addmm(t.float(), b.float(), a.float(), alpha=spec["alpha"] / spec["r"]).to(t.dtype)
    need(torch.isfinite(merged).all().item(), "nonfinite adapter")
    return merged


def export(
    track,
    index=None,
    *,
    base=BASE,
    original=ORIGINAL_DIR,
    adapter=ADAPTER_DIR,
    out=WORK,
    parents_root=PARENTS_ROOT,
):
    """Stream full weights one shard at a time. Only adapter targets can change."""
    import torch
    from safetensors.torch import load_file
    import dev_s25_soup_selector as cr

    os.environ["TMPDIR"] = os.environ.get("TRAINING_SCRATCH_DIR", str(SCRATCH))
    torch.set_num_threads(8)
    rt = runtime()
    spec = rt.read(rt.ROOT / "jobs.json")[track]
    parents = (
        [cr.Checkpoint(base)]
        if index is None
        else [cr.Checkpoint(parents_root / f"p{i}") for i in range(3)]
    )
    src = parents[0]
    need(all(c.spec == src.spec and c.config == src.config for c in parents), "checkpoint structure")
    targets = {
        k for k in src.layout if k.endswith(".weight") and re.fullmatch(spec["target_modules"], k[:-7])
    }
    need(len(targets) == spec["modules"], "unexpected target count")
    routers = {}
    if track == "ft-gemma":
        routers = cr.router_hashes(cr.Checkpoint(original))
        need(len(routers) == 90 and all(cr.router_hashes(p) == routers for p in parents), "router drift")
    if index is None:
        cfg = rt.read(adapter / "adapter_config.json")
        need(
            cfg["r"] == spec["r"]
            and cfg["lora_alpha"] == spec["alpha"]
            and cfg.get("bias", "none") == "none"
            and not any(
                cfg.get(k)
                for k in (
                    "use_dora",
                    "use_rslora",
                    "modules_to_save",
                    "rank_pattern",
                    "alpha_pattern",
                    "fan_in_fan_out",
                )
            ),
            "unsupported adapter",
        )
        factors = delta(load_file(adapter / "adapter_model.safetensors"), spec)
        need(set(factors) == targets, "adapter schema")
    else:
        weights = cr.GRID[int(index)]
    dest = out / "merged"
    dest.mkdir()
    for name in (
        "config.json",
        "model.safetensors.index.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "processor_config.json",
    ):
        shutil.copyfile(src.root / name, dest / name)
    from contextlib import ExitStack

    changed = 0
    for name, keys in src.shards.items():
        # Only write to a fresh destination. Keep the header and untouched
        # regions byte-identical, including tied parameters and routers.
        path = dest / name
        shutil.copyfile(src.root / name, path)
        with ExitStack() as stack, path.open("r+b") as out_file:
            header_len = int.from_bytes(out_file.read(8), "little")
            header = json.loads(out_file.read(header_len))
            readers = [stack.enter_context(p.reader(keys)) for p in parents]
            for k in sorted(targets.intersection(keys)):
                t = readers[0](k)
                value = (apply_delta(t, factors[k], spec) if index is None else
                         cr.interpolate(k, [f(k) for f in readers], weights, False, False))
                changed += int(not torch.equal(t, value))
                lo, hi = header[k]["data_offsets"]
                raw = value.contiguous().view(torch.uint8).numpy().tobytes()
                need(len(raw) == hi - lo and value.dtype == t.dtype, "tensor layout")
                out_file.seek(8 + header_len + lo)
                need(out_file.write(raw) == len(raw), "short tensor write")
                del raw, value
    need(index is not None or changed > 0, "adapter vanished after casting")
    saved = cr.Checkpoint(dest)
    need(
        saved.spec == src.spec and (not routers or cr.router_hashes(saved) == routers), "export readback"
    )
    (out / "merge.json").write_text(
        json.dumps(
            dict(
                routers_verified=len(routers),
                targets=len(targets), changed=changed,
                grid=index,
                weights=None if index is None else weights,
                files=saved.hashes(),
            )
        )
    )


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "contexts":
        contexts(WORK / "contexts.json")
    elif action == "train":
        train(*args)
    elif action == "export":
        export(*args)
    else:
        raise SystemExit("unknown worker")
