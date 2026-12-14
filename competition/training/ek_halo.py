"""CPU preflight and rank entry points inside the pinned training image."""

import hashlib
import json
import math
import os
import sys
from pathlib import Path
from unittest.mock import patch

_VENDOR_DIR = Path(__file__).resolve().parent / "_vendor"
if _VENDOR_DIR.is_dir() and str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))

KIT = Path(os.environ.get("TRAINING_KIT_DIR", "competition/training"))
OUT = Path(os.environ.get("TRAINING_CHECKED_DIR", "/checked"))
BASE_DIR = Path(os.environ.get("TRAINING_BASE_DIR", "/base"))
SCRATCH_DIR = Path(os.environ.get("TRAINING_SCRATCH_DIR", "/scratch"))
FINAL = "<|channel|>final<|message|>"
CAP = 960
TORCHRUN = [
    "--nnodes=1",
    "--nproc_per_node=8",
    "--master_addr=127.0.0.1",
    "--master_port=29500",
]


def need(x, msg):
    if not x:
        raise ValueError(msg)


def load(p):
    return json.loads(p.read_bytes())


def lines(p):
    with p.open() as f:
        yield from map(json.loads, f)


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, allow_nan=False) + "\n")


def signature(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def cpu():
    need(
        os.environ["CUDA_VISIBLE_DEVICES"] == ""
        and not list(Path("/dev").glob("nvidia*")),
        "visible accelerator",
    )
    need(
        os.environ["NCCL_SOCKET_IFNAME"] == os.environ["GLOO_SOCKET_IFNAME"] == "lo",
        "loopback",
    )


def parse(stage, root=KIT):
    from torch.distributed.run import get_args_parser
    from v3pp_halo import parse_stage

    config = root / stage / "train.yaml"
    cli = get_args_parser().parse_args([*TORCHRUN, str(KIT / "ek_halo.py"), str(config)])
    need(
        cli.master_addr == "127.0.0.1"
        and cli.master_port == 29500
        and not cli.standalone
        and int(cli.nproc_per_node) == 8,
        "torchrun",
    )
    args, cfg, model, dist = parse_stage(config, 8, stage == "sft")
    need(
        args.test_size is None
        and cfg.save_steps == cfg.max_steps
        and cfg.bf16
        and model.use_peft
        and model.lora_r == 8
        and model.lora_alpha == 16
        and dist.expert_parallel_size == 8
        and not dist.fsdp_reshard_after_forward
        and cfg.gradient_checkpointing and cfg.gradient_checkpointing_kwargs == {"use_reentrant": True}
        and cfg.per_device_train_batch_size == 1
        and os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == "expandable_segments:True"
        and set(model.lora_target_modules) == {s + "_proj" for s in "qkvo"},
        "training configuration",
    )
    if stage == "sft":
        need(
            cfg.num_train_epochs == 1.5
            and args.train_on_completions_only
            and not args.train_on_last_assistant_only,
            "SFT",
        )
    else:
        need(
            cfg.loss_type == "dapo"
            and cfg.drop_degenerate_groups
            and cfg.kl_beta == 0.05
            and cfg.use_chunked_grpo_logprobs,
            "GRPO",
        )
    return model


def lora(model):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    from halo.model_loading.parallel.peft_setup import (
        build_peft_config,
        verify_adapters_trainable,
    )
    from peft import get_peft_model
    from safetensors import safe_open

    index = load(BASE_DIR / "model.safetensors.index.json")["weight_map"]
    for name in set(index.values()):
        with safe_open(BASE_DIR / name, framework="pt", device="cpu") as f:
            need(
                set(f.keys()) == {k for k, v in index.items() if v == name},
                "shard coverage",
            )
    cfg = AutoConfig.from_pretrained(str(BASE_DIR), local_files_only=True)
    need(cfg.model_type == "gpt_oss" and cfg.num_hidden_layers == 24, "architecture")
    del cfg.quantization_config
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
        adapter = build_peft_config(net, model)
        net = get_peft_model(net, adapter)
    verify_adapters_trainable(net)
    from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
    enable_scoped_gradient_checkpointing(net, gradient_checkpointing_kwargs={"use_reentrant": True})
    need(net.is_gradient_checkpointing, "inactive EP checkpointing")
    params = dict(net.named_parameters())
    targets = {
        f"model.layers.{i}.self_attn.{p}_proj" for i in range(24) for p in "qkvo"
    }
    expected = {
        f"base_model.model.{x}.lora_{k}.default.weight" for x in targets for k in "AB"
    }
    actual = {k for k, v in params.items() if v.requires_grad}
    routers = {k for k in params if ".router." in k}
    need(
        actual == expected
        and len(routers) == 48
        and not (actual & routers)
        and all(t + ".weight" in index for t in targets),
        "unfrozen router or target mismatch",
    )
    return dict(
        matched=len(targets),
        modules=sorted(targets),
        scoped_checkpointing=bool(net.is_gradient_checkpointing),
        trainable_tensors=len(actual),
        trainable_parameters=sum(params[k].numel() for k in actual),
        router_tensors=len(routers),
        trainable_router_parameters=0,
    )


def contexts():
    """Freeze the same dated tool observations for each of four on-policy final draws."""
    import phase2_runtime as dq
    import statistical_ledger_validator as cv
    import chronos_halo_env as ar

    env = dq.guarded(ar.ChronosRewindEnvironment)(
        offline=True, max_turns=3, ledger_bytes=18000
    )
    env.verify_backend()
    for r in lines(KIT / "online.jsonl"):
        ctx = {k: r[k] for k in ("endpoint_id", "as_of", "answer")}
        t = env._reset_single(r["prompt"], ctx)
        need(
            [dict(role=m.role, content=m.content) for m in t.messages] == r["messages"],
            "prompt mismatch",
        )
        trg = ar.roster()["targets"][r["endpoint_id"]]
        q = (
            " ".join([*trg["drugs"][:2], *trg["indication"][:1]])[:260]
            or "prior evidence"
        )
        for name, args in [
            ("query_registry_prior", {}),
            ("search_clinical_web", dict(query=q, max_results=1)),
        ]:
            action = json.dumps(dict(tool=name, args=args), ensure_ascii=False)
            t.add_message(ar.Message.assistant(action))
            step = env._step_single(t, action)
            need(
                not step.done,
                "incomplete tool step " + str(t.info.get("ledger_failure")),
            )
        ledger = t.info["_ledger"]
        state = cv.parse(ledger.removeprefix(cv.OPEN).removesuffix(cv.CLOSE))
        need(
            state["turns_left"] == 1
            and state["as_of"] == r["as_of"]
            and state["prior"] is not None,
            "unbound ledger",
        )
        prompt = [
            dict(role=m.role, content=m.content)
            for m in env.observation_view(t.messages)
        ]
        design = cv.target_line(state)
        yield dict(
            messages=prompt,
            ledger=ledger,
            design=design,
            sources=len(state["sources"]),
            evidence=[
                "Evidence " + span + " [" + sid + "]"
                for sid, spans in state["spans"].items()
                if sid != "S0"
                for span in spans
                if len(span) < 280
            ],
            task="rollout",
            seed=42,
            **ctx,
        )


def tokens():
    from transformers import AutoTokenizer, AutoConfig, GenerationConfig
    from halo.data.turn_markers import resolve_eos_token_ids

    tok = AutoTokenizer.from_pretrained(str(BASE_DIR), local_files_only=True)
    tok.chat_template = (KIT / "sft/harmony_v3.jinja").read_text()
    eos = resolve_eos_token_ids(
        tok,
        AutoConfig.from_pretrained(str(BASE_DIR)),
        GenerationConfig.from_pretrained(str(BASE_DIR)),
    )
    return tok, eos


def sft(tok, eos):
    from halo.data.pipeline.text_rows import tokenize_training_row
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM

    eos = eos | {tok.convert_tokens_to_ids("<|end|>")}
    collate = DataCollatorForCompletionOnlyLM(
        "<|start|>assistant", tokenizer=tok, eos_token_ids=eos
    )
    weights = {}
    peak = 0
    for r in lines(KIT / "sft/inputs.jsonl"):
        out = tokenize_training_row(r, tok, eos, conversation_field="messages")
        ids = out["input_ids"]
        need(
            ids[-1] == tok.convert_tokens_to_ids("<|return|>") and len(ids) <= 8192,
            "SFT overflow",
        )
        labels = collate([out])["labels"][0].tolist()
        need(
            labels[-1] == ids[-1]
            and labels[0] == -100
            and labels.count(tok.convert_tokens_to_ids("<|channel|>"))
            == sum(m["role"] == "assistant" for m in r["messages"]),
            f"SFT mask {len(weights)} {labels[-1]} {ids[-1]} {labels.count(tok.convert_tokens_to_ids('<|channel|>'))} {len(r['messages'])}",
        )
        weights[signature(ids)] = r["weight"]
        peak = max(peak, len(ids))
    need(len(weights) == 3431, "duplicate rendered SFT")
    save(OUT / "weights.json", weights)
    return dict(rows=len(weights), maximum=peak, truncated=0)


def captured(source, tok):
    """Use the exact sampled tokens after the forced final header for GRPO-2."""
    from scripts.training.grpo.offline import render_offline_grpo_row

    table = {}
    for r in lines(source):
        texts = [c[0]["content"] for c in r["completions"]]
        row = render_offline_grpo_row(r, tok, None, None)
        prefix = row["prompt"] + "<|start|>assistant" + FINAL
        ids = tok.encode(prefix, add_special_tokens=False)
        need(signature(ids) == r["expected"] and len(ids) <= 11264, "rollout prefix")
        emitted = []
        reasons = r.get("finish_reasons", ["stop"] * len(texts))
        for tokens, text, full, reason in zip(
            r["sampled"], texts, row["completions"], reasons, strict=True
        ):
            need(
                0 < len(tokens) <= CAP
                and tok.decode(tokens, skip_special_tokens=False) == text
                and full == "<|start|>assistant" + FINAL + text + "<|return|>",
                "sample changed",
            )
            need(reason in ("stop", "length"), "unknown finish reason")
            # Never train an invented end token after a capped prefix.
            emitted.append(tokens if reason == "length" else
                           tokens + [tok.convert_tokens_to_ids("<|return|>")])
        key = signature([row["prompt"], row["completions"]])
        need(key not in table, "duplicate rollout")
        table[key] = (ids, emitted)

    def lookup(prompt, completions, tokenizer, **kwargs):
        return table[signature([prompt, completions])]

    return lookup


def pair_test(tok, eos, source, config):
    from scripts.training.grpo.offline import render_offline_grpo_row
    from halo.data.pipeline.prompt_completion import tokenize_prompt_completions
    from offline_masked import harmony_token_spec, compute_harmony_assistant_mask

    if source.parent.name == "grpo2":
        tokenize_prompt_completions = captured(source, tok)
    spec = harmony_token_spec(tok)
    del spec["tool_prefixes"]
    n = peak = pr = cr = count = 0
    for r in lines(source):
        counts = [sum(m["role"] == "assistant" for m in c) for c in r["completions"]]
        x = render_offline_grpo_row(r, tok, None, None)
        p, cs = tokenize_prompt_completions(
            x["prompt"],
            x["completions"],
            tok,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode="keep_end",
            joint_boundary=False,
            eos_token_ids=eos,
        )
        need(
            len(p) <= config["max_prompt_length"] and "Reasoning: low" in x["prompt"],
            "GRPO prefix overflow",
        )
        reasons = r.get("finish_reasons", ["stop"] * len(cs))
        for ids, k, reason in zip(cs, counts, reasons, strict=True):
            need(
                (reason == "length" or ids[-1] in spec["return_token_ids"])
                and len(ids) <= config["max_completion_length"],
                "GRPO completion overflow",
            )
            mask = compute_harmony_assistant_mask(p + ids, **spec)[len(p) :]
            need(
                mask[-1]
                and sum(v and not prev for v, prev in zip(mask, [0] + mask)) == k,
                "action mask",
            )
            peak = max(peak, len(p) + len(ids))
            cr = max(cr, len(ids))
            count += 1
        pr = max(pr, len(p))
        n += 1
    return dict(
        groups=n,
        sequences=count,
        prompt_max=pr,
        completion_max=cr,
        maximum=peak,
        truncated=0,
    )


def load_training(source, field):
    """Use the script's declared columns, including optional chat template fields."""
    from types import SimpleNamespace
    from v3pp_halo import parse_stage
    from halo.entrypoints.data_setup import load_script_datasets
    from halo.data.sources.loading import load_datasets, load_datasets_auto

    sft = field == "messages"
    config = source.with_name("train.yaml")
    if not config.is_file():
        config = KIT / source.parent.name / "train.yaml"
    args, _, _, _ = parse_stage(config, 8, sft)
    if source.is_relative_to(SCRATCH_DIR):
        args.dataset = [str(source)]  # Synthetic replay in place of the live file.
    need(args.dataset == [str(source)], "training input path")
    mesh = SimpleNamespace(get_data_parallel_rank=lambda: 0, data_parallel_size=8)
    ds, sharded = load_script_datasets(
        args, mesh, loader=load_datasets_auto if sft else load_datasets,
        conversation_field=args.conversation_field if sft else field,
    )
    if sft:
        ds, preprocessed = ds
        need(not preprocessed, "unexpected SFT dataset")
    need(not sharded and "weight" in ds["train"].column_names, "sample weight dropped")
    return ds["train"]


def fixture(tok, eos):
    # Exercise the exact GRPO-2 input path without exporting synthetic answers.
    from tempfile import TemporaryDirectory
    from offline_masked import AssistantMaskedOfflineGRPOCollator
    import statistical_ledger_validator as cv

    with TemporaryDirectory(dir=str(SCRATCH_DIR)) as tmp:
        source = Path(tmp) / "grpo2/inputs.jsonl"
        source.parent.mkdir()
        with source.open("w") as file:
            for r in lines(OUT / "online.jsonl"):
                draws = []
                for p in (0.2, 0.4, 0.6, 0.8):
                    text = json.dumps(
                        dict(
                            completion="Unknown completion",
                            timing="Unknown follow-up",
                            transfer="Unknown transfer",
                            forecast="Inference variability could obscure benefit [S0]",
                            design=r["design"],
                            p_A=p,
                        ),
                        ensure_ascii=False,
                    )
                    cv.validate(r["ledger"], text)
                    draws.append(text)
                item = dict(
                    prompt=r["messages"],
                    expected=r["expected"],
                    weight=1.0,
                    completions=[[dict(role="assistant", content=t)] for t in draws],
                    sampled=[tok.encode(t, add_special_tokens=False) for t in draws],
                    rewards=[0.1, 0.3, 0.7, 0.9],
                    finish_reasons=["stop"] * 4,
                )
                if file.tell() == 0:
                    # Emulate a full-cap partial JSON string using noncanonical token boundaries.
                    ids = tok.encode('{"forecast":"', add_special_tokens=False)
                    ids += [tok.encode("x", add_special_tokens=False)[0]] * (CAP - len(ids))
                    item["sampled"][0] = ids
                    item["completions"][0][0]["content"] = tok.decode(ids, skip_special_tokens=False)
                    item["finish_reasons"][0] = "length"
                    item["rewards"][0] = 0.0
                file.write(json.dumps(item) + "\n")
        dataset = load_training(source, "prompt")
        need(len(dataset) == 300, "live loader")
        from scripts.training.grpo.offline import render_offline_grpo_row
        from halo.trainers.grpo.offline import group_rows

        row = render_offline_grpo_row(dataset[0], tok, None, None)
        with (
            patch.object(
                group_rows, "tokenize_prompt_completions", captured(source, tok)
            ),
            patch.object(group_rows, "compute_group_advantages", centered),
        ):
            batch = group_rows.tokenize_offline_grpo_rows(
                {k: [row[k]] for k in ("prompt", "completions", "rewards")},
                [0],
                processing_class=tok,
                max_prompt_length=11264,
                max_completion_length=1024,
                advantage_method="minmax",
                best_completion_emphasis=1.5,
                eos_token_ids=eos,
            )
        collate = AssistantMaskedOfflineGRPOCollator(
            tokenizer=tok,
            pad_token_id=tok.pad_token_id,
            max_completion_length=1024,
            separate_loss_mask=True,
        )
        result = collate([{k: v[i] for k, v in batch.items()} for i in range(4)])
        need(
            (result["completion_loss_mask"] == result["completion_attention_mask"])
            .all()
            .item()
            and result["advantage"][0] < 0 < result["advantage"][-1]
            and batch["completion_input_ids"][0] == dataset[0]["sampled"][0],
            "sample mask or reward direction",
        )
        return pair_test(tok, eos, source, load(KIT / "grpo2/train.yaml"))


def check(live=False):
    cpu()
    import torch

    if live:
        root = KIT
        parse("grpo2", root)
        report = pair_test(
            *tokens(), root / "grpo2/inputs.jsonl", load(root / "grpo2/train.yaml")
        )
        need(report["sequences"] == 4 * report["groups"] > 0, "live group shape")
        need(len(load_training(root / "grpo2/inputs.jsonl", "prompt")) == report["groups"],
             "live loader mismatch")
        save(OUT / "live.json", report)
        return
    models = [parse(s) for s in ("sft", "grpo1", "grpo2")]
    print("parsed", flush=True)
    import check_mix
    report = {"lora": lora(models[0]), "configs": 3, "mixture": check_mix.test()}
    print("PEFT verified", flush=True)
    tok, eos = tokens()
    from ek_infer import encode_request

    for name, data in (
        ("online", contexts()),
        ("eval", lines(KIT / "evaluation.jsonl")),
        ("dev", lines(KIT / "dev_requests.jsonl")),
    ):
        peak = source_count = 0
        with (OUT / (name + ".jsonl")).open("w") as file:
            for n, r in enumerate(data, 1):
                req = encode_request(tok, r)
                peak = max(peak, len(req["ids"]))
                source_count += int(r.get("sources", 0) > 0)
                if name == "online":
                    need(len(req["ids"]) <= 11264, "online context budget")
                    file.write(
                        json.dumps(
                            dict(r, expected=signature(req["ids"])), ensure_ascii=False
                        )
                        + "\n"
                    )
                else:
                    file.write(json.dumps(signature(req["ids"])) + "\n")
        report[name] = dict(rows=n, maximum=peak, truncated=0)
        if name == "online":
            need(n == 300, "incomplete online set")
            report[name]["with_search_results"] = source_count
        print(name, report[name], flush=True)
    report["synthetic_grpo2"] = fixture(tok, eos)
    print("Fixture passed", flush=True)
    for stage, field, total in [("sft", "messages", 3431), ("grpo1", "prompt", 640)]:
        need(
            len(load_training(KIT / stage / "inputs.jsonl", field)) == total,
            "training rows lost",
        )
    report["verified_script_loaders"] = ["sft", "grpo1", "grpo2"]
    report["sft"] = sft(tok, eos)
    print(report["sft"], flush=True)
    cfg = load(KIT / "grpo1/train.yaml")
    for name, path, size in [
        ("selected", KIT / "grpo1/inputs.jsonl", 640),
        ("pool", Path("/sources/pairs.jsonl"), 1694),
    ]:
        report[name] = pair_test(tok, eos, path, cfg)
        need(report[name]["sequences"] == 2 * size, "completion coverage")
        print(name, report[name], flush=True)
    need(not torch.cuda.is_initialized(), "unexpected CUDA")
    save(OUT / "halo.json", report)


def centered(rewards_list, method, best_completion_emphasis):
    """The offline binary adapter's mean centering, extended to actual reward gaps."""
    need(
        method == "minmax"
        and len(rewards_list) in (2, 4)
        and all(map(math.isfinite, rewards_list)),
        "contrast",
    )
    mean = sum(rewards_list) / len(rewards_list)
    return [
        (r - mean) * (best_completion_emphasis if r == max(rewards_list) else 1.0)
        for r in rewards_list
    ]


def guard_training(script, stage):
    original = script.run_trainer

    def checked(trainer, *args, **kwargs):
        # Halo clears the args flag after installing its scoped EP checkpoint function.
        need(trainer.model.is_gradient_checkpointing
             and trainer.args.gradient_checkpointing_kwargs["use_reentrant"] is True
             and not trainer.parallelism_config.fsdp_reshard_after_forward
             and (stage == "sft" or trainer._use_chunked_grpo_logprobs),
             "effective training memory policy")
        return original(trainer, *args, **kwargs)
    script.run_trainer = checked


def train(stage):
    need(
        os.environ.get("EK_EXECUTE") == "1"
        and os.environ.get("CUDA_VISIBLE_DEVICES")
        and os.environ.get("WORLD_SIZE") == "8",
        "authorized ranks only",
    )
    if stage == "sft":
        from scripts.training import sft as script
        from halo.data.collators import factory
        from halo.entrypoints.script import with_distributed_teardown

        guard_training(script, stage)
        weights = load(KIT / "weights.json")
        compute = script.DistributedSFTTrainer.compute_loss
        select = script.select_data_collator
        resolve = factory.resolve_eos_token_ids

        def ends(tok, *args):
            return resolve(tok, *args) | {tok.convert_tokens_to_ids("<|end|>")}

        def weighted_collator(*args, **kwargs):
            collator = select(*args, **kwargs)

            def batch(rows):
                (row,) = rows
                out = collator(rows)
                out["clinical_weight"] = weights[
                    signature(list(map(int, row["input_ids"])))
                ]
                return out

            return batch

        def weighted_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            weight = inputs.pop("clinical_weight")
            result = compute(
                self,
                model,
                inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )
            return (
                (result[0] * weight, result[1]) if return_outputs else result * weight
            )

        with (
            patch.object(factory, "resolve_eos_token_ids", ends),
            patch.object(script, "select_data_collator", weighted_collator),
            patch.object(script.DistributedSFTTrainer, "compute_loss", weighted_loss),
        ):
            with_distributed_teardown(script.main)()
    else:
        import halo.trainers.grpo.offline.group_rows as groups
        import offline_masked
        from scripts.training.grpo import offline

        guard_training(offline, stage)
        tokenize = groups.tokenize_prompt_completions
        if stage == "grpo2":
            tok, _ = tokens()
            tokenize = captured(Path(load(Path(sys.argv[1]))["dataset"][0]), tok)
        render = offline.render_offline_grpo_row

        def weighted_render(row, *args, **kw):
            weight = row.get("weight", 1.0)
            out = render(row, *args, **kw)
            out["rewards"] = [weight * v for v in out["rewards"]]
            return out

        with (
            patch.object(groups, "compute_group_advantages", centered),
            patch.object(groups, "tokenize_prompt_completions", tokenize),
            patch.object(offline, "render_offline_grpo_row", weighted_render),
        ):
            offline_masked.main()


if __name__ == "__main__":
    if sys.argv[1] in ("validate", "live"):
        check(sys.argv[1] == "live")
    else:
        train(Path(sys.argv[1]).parent.name)
