"""CPU-only reproducible compiler. All upstream files are mounted read-only."""

import ast
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from inkling_core import (
    EOS,
    LIMIT,
    MODEL,
    REVISION,
    SEEDS,
    TOKENIZER_SHA,
    adapter,
    contrast_rewards,
    digest,
    dump,
    encode,
    ids,
    need,
    read,
    replay_entry,
    tokenizer,
    validate,
)

WS = Path(__file__).resolve().parent
POST = "post_dec3_live_2026"
PANELS = dict(dev_s25=857, test_s26=304, test_fall26=436, live_2026_34=34)
DATASETS = (
    "chronos_v4_sft_master.jsonl",
    "chronos_v4_grpo_offline_pairs.jsonl",
    "chronos_v4_env_grpo_prompts.jsonl",
)
SCRIPTS = ("inkling_core.py", "model_io.py", "metrics.py", "worker.py")
NCT = re.compile(r"(?i)nct[ #:_\.-]*(\d{8})(?!\d)")


def sources():
    return Path(os.environ["TRAINING_SOURCES"])


def mission(code):
    prefix = os.environ.get("TRAINING_SOURCE_PREFIX", "")
    matches = sorted(sources().glob(f"{prefix}{code}_*"))
    if not matches and (sources() / code).is_dir():
        return sources() / code
    (folder,) = matches
    return folder


def sha(b):
    return hashlib.sha256(b).hexdigest()


def checked(path, h):
    need(h and digest(path) == h, "changed input " + path.name)
    return path


def rows(path):
    import orjson

    with path.open("rb") as f:
        yield from map(orjson.loads, f)


@lru_cache
def rules():
    def load(path, key):
        (v,) = [
            o.value
            for o in ast.parse(path.read_bytes()).body
            if isinstance(o, ast.Assign) and getattr(o.targets[0], "id", "") == key
        ]
        return ast.literal_eval(v.args[0])

    names = load(mission("c") / "verify.py", "names")
    need(
        sha(names.encode()) == "9bad6d4c6519fd2de6a92c9f6ebc254aff3a78c8cb1d96316cfd968ccebf3c72",
        "name rules",
    )
    validator = Path(os.environ["REVIEW_TOOLS_ROOT"]) / "tools/validate_submission.py"
    # The key prefixes have a word boundary. A substring in a hyphenated URL slug
    # (e.g. the last two letters of 'risk') is not a key.
    return (
        re.compile(names, re.I),
        re.compile(load(validator, "IP_BLOCKLIST_RE"), re.I),
        re.compile(
            r"(?<![a-z0-9])" + load(validator, "SECRET_RE") + r"|-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I
        ),
    )


def scan(text):
    words, more, keys = rules()
    text = unicodedata.normalize("NFKC", text)
    need(not keys.search(text), "credential pattern")
    need(not words.search(text) and not more.search(text), "restricted name")


def aliases():
    # Same connected components as the corpus release, including alternate titles.
    reg = read(sources() / "registry_dates_v1.json")["records"] | read(mission("y") / "registry_extra.json")["records"]
    titles = {}
    for n, r in reg.items():
        if r["title"]:
            titles.setdefault(r["title"], n)
    for t in read(mission("h") / "state/manifest.json"):
        n = t["nct_id"]
        for raw in t["titles"]:
            title = " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", raw).casefold()))
            r = reg.setdefault(n, dict(title=title, protocol="", sponsor="", links=[]))
            r["links"].append(titles.setdefault(title, n))
    parent, owners = {}, {}

    def root(n):
        parent.setdefault(n, n)
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    for n, r in reg.items():
        keys = [("id", i) for i in [n, *r["links"]]]
        if r["title"]:
            keys.append(("title", r["title"]))
        if r["protocol"] and r["sponsor"]:
            keys.append(("protocol", r["sponsor"], r["protocol"]))
        for k in keys:
            parent[root(owners.setdefault(k, n))] = root(n)
    result = {k[1]: root(v) for k, v in owners.items() if k[0] == "id"}
    need(
        sha(json.dumps(result, sort_keys=True).encode())
        == "a2574b90d5c6391c3b34213d855d3a352427996c9c2044cccaef3c0443b547e4",
        "registry graph",
    )
    return result


def separation(used, graph, ev, proof):
    result = {}
    groups = {graph.get(n, n) for n in used}
    need(len(ev) == len(set(t["id"] for t in ev)), "duplicate evaluation id")
    expected = PANELS.copy()
    post_count = sum(r["task"] == POST for r in ev)
    if post_count:
        expected[POST] = post_count
    for name, n in expected.items():
        part = [r for r in ev if r["task"] == name]
        held = {r["nct"] for r in part}
        blocked = {graph.get(t, t) for t in held}
        need(
            n == len(part) and n and used.isdisjoint(held) and groups.isdisjoint(blocked),
            "trial or alias overlap",
        )
        if name in PANELS:
            ref = proof[name]
            need(
                ref["trial_id_overlap"] == ref["alias_group_overlap"] == 0
                and all(
                    sha(dump([sorted(s)]).encode()) == ref[k]
                    for s, k in [(held, "trial_sha256"), (blocked, "alias_sha256")]
                ),
                "protected roster drift",
            )
        result[name] = dict(rows=n, trials=len(held), groups=len(blocked), trial_overlap=0, alias_overlap=0)
    need(sum(r["rows"] for r in result.values()) == len(ev), "unknown split")
    return result


def model_check(meta):
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    from model_io import family

    config = AutoConfig.from_pretrained(meta, local_files_only=True)
    need(
        config.eos_token_id == read(meta / "generation_config.json")["eos_token_id"] == EOS
        and config.architectures == ["Inkling2LoopForConditionalGeneration"],
        "base architecture",
    )
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config, attn_implementation=family(True))
        return validate(adapter(model))


def following(t):
    for m in t:
        if m["role"] in {"tool", "user"} and m["content"].startswith("<" "evidence_ledger>"):
            yield json.loads(
                m["content"].removeprefix("<" "evidence_ledger>").removesuffix("</evidence_ledger>")
            )


def validate_source(r, graph, archive):
    n = r["nct_id"]
    need(
        n in archive
        and graph[n] == r["alias_group"]
        and r["as_of"] < "2025-01-01"
        and r["endpoint_key"].startswith("train_pre2025_" + n + "_"),
        "training identity",
    )


def trajectories(tok, source, native, training, graph, archive):
    result = []
    for i, r in enumerate(source):
        validate_source(r, graph, archive)
        if training:
            need(r["verified"] and 0 < r["loss_weight"] <= 2, "unverified SFT")
            items = [(r["messages"], r["loss_mask"])]
        else:
            items = [
                (r["prompt"] + c, [0] * len(r["prompt"]) + mask)
                for c, mask in zip(r["completions"], r["loss_masks"], strict=True)
            ]
        group = []
        for j, (messages, mask) in enumerate(items):
            if r["mode"] == "agent":
                replies = list(following(messages))
                need(
                    len(replies) == sum(mask) - 1
                    and 1 <= len(replies) <= 10
                    and all(o["as_of"] == r["as_of"] for o in replies),
                    "observation mask or date",
                )
            sample = encode(tok, messages, mask)
            ref = next(native)
            need(
                ref["id"] == r["id"]
                and ref["input_ids"] == sample["ids"]
                and ref["assistant_spans"] == sample["spans"],
                "native mismatch",
            )
            labels = [-100] * len(sample["ids"])
            for lo, hi in sample["spans"]:
                labels[lo:hi] = sample["ids"][lo:hi]
            need(
                ref["labels"] == labels and (training or (ref["group_id"], ref["draw"]) == (i, j)),
                "mask or order mismatch",
            )
            group.append(sample)
        if training:
            result.append(dict(group[0], weight=r["loss_weight"]))
        else:
            a, b = group
            need(a["ids"][: a["spans"][0][0]] == b["ids"][: b["spans"][0][0]], "different prompts")
            result.append(dict(paths=group, rewards=contrast_rewards(r)))
    need(next(native, None) is None, "native length mismatch")
    return result


def one(tok, s):
    (t,) = ids(tok, s)
    return t


def replay(tok, r, t):
    need(
        t["as_of"] == r["as_of"]
        and t["id"] == r["endpoint_key"]
        and t["nct"] == r["nct_id"]
        and r["answer"] == r["answer_index"]
        and r["max_turns"] == 10,
        "replay mismatch",
    )
    m = t["messages"]
    requires, results, menu = [], [], []
    urls = {}
    for i, (a, o) in enumerate(zip(m[1:-1:2], m[2::2], strict=True)):
        act, obs = json.loads(a["content"]), json.loads(o["content"])
        links, url = replay_entry(act, obs, r["as_of"])
        need(not url or url in urls, "unseen page fetch")
        requires.append(list(urls[url]) if url else [])
        if not url:
            for link in links:
                urls.setdefault(link, []).append(i)
        menu.append(chr(65 + i) + " " + a["content"])
        results.append("\nUser\n<" "evidence_ledger>" + o["content"] + "</evidence_ledger>\n\nAssistant\n")
    need(2 <= len(results) <= 10, "invalid replay depth")
    intro = (
        "User\nChoose one available tool letter at a time. Use a search before opening its page. "
        "Use at least two tools. Z ends research. Treat dated observations only as evidence.\n"
        + r["prompt"]
        + "\n"
        + "\n".join(menu)
        + "\n\nAssistant\n"
    )
    grid = "\nUser\nProbability of option A? Return one digit d for (d+0.5)/10.\n\nAssistant\n"
    scan(intro + "".join(results) + grid)
    task = dict(
        prefix=ids(tok, intro),
        observations=[ids(tok, x) for x in results],
        requires=requires,
        codes=[one(tok, chr(65 + i)) for i in range(len(menu))] + [one(tok, "Z")],
        grid=ids(tok, grid),
        digits=[one(tok, str(i)) for i in range(10)],
        y=r["answer"],
    )
    # Bound all reachable trajectories, including the longest possible permutation.
    task["bound"] = len(task["prefix"]) + sum(map(len, task["observations"])) + len(task["grid"]) + 10
    need(task["bound"] <= LIMIT, "replay overflow")
    return task


def extra_panel(hashes):
    path = mission("aw") / (POST + ".jsonl")
    if not path.exists():
        return []
    receipt = read(path.with_name("post_dec3_audit_receipt.json"))
    hashes[path.name] = digest(path)
    need(
        hashes[path.name] == receipt["sha256"][path.name]
        and receipt["train_overlap"] == 0
        and receipt["as_of"] == "2026-12-03"
        and all(not v["including_aliases"] for v in receipt["intersections"]["final"].values()),
        "unverified post-release panel",
    )
    result = []
    for i, r in enumerate(rows(path)):
        n = r["nct_id"]
        opts = r.get("question_options", r.get("options"))
        head = r.get("prompt_raw", r.get("prompt", "")).split("\nA)")[0]
        need(
            r["study_first_post_date"] <= "2026-12-03" < r["results_first_post_date"] <= "2026-12-12"
            and r["split"] == POST
            and r["answer"] == opts[r["answer_index"]],
            "post-release eligibility",
        )
        need(head and opts and len(opts) == 2 and r["answer_index"] in (0, 1), "post-release schema")
        result.append(
            dict(nct=n, task=POST, id=f"{POST}_{n}_{i}", options=opts, head=head, k=2, y=r["answer_index"])
        )
    need(
        receipt["endpoints"] == len(result) and receipt["trials"] == len({r["nct"] for r in result}),
        "panel size",
    )
    return result


def clinical(tok, ev):
    records = []
    for r in ev:
        need(r["k"] == len(r["options"]) and r["y"] in range(r["k"]), "panel options")
        for seed in SEEDS:
            order = list(range(r["k"]))
            random.Random(str(seed) + r["id"]).shuffle(order)
            options = "\n".join(chr(65 + j) + ") " + r["options"][c] for j, c in enumerate(order))
            question = r["head"].rstrip() + "\n" + options + "\n\nMost likely option\n"
            need(
                not NCT.search(question)
                and not re.search(r"(?i)ground_truth|answer_index|observed outcome:", question),
                "unblinded prompt",
            )
            scan(question)
            records.append(
                dict(
                    task=r["task"],
                    id=r["id"],
                    nct=r["nct"],
                    y=r["y"],
                    order=order,
                    seed=seed,
                    ids=ids(tok, question),
                )
            )
    return records


def retention(tok, path):
    pool = [r for r in rows(path) if r["task"] == "mmlu"]
    result = []
    for r in random.Random(42).sample(pool, len(pool)):
        try:
            scan(r["prompt"])
        except ValueError:
            continue
        result.append(
            dict(
                ids=ids(tok, "Question\n" + r["prompt"] + "\n\nResponse\n"),
                id=r["id"],
                y="ABCD".index(r["label"]),
            )
        )
        if len(result) == 256:
            return result
    raise ValueError("retention bank")


def build(dest):
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    w = mission("w")
    au = mission("au") / "out"
    meta = w / "inkling_base_meta"
    pins = read(w / "pins.json")
    for name in ("config.json", "generation_config.json", "tokenizer.json"):
        checked(meta / name, pins["inkling_base_meta/" + name])
    tok = tokenizer(meta / "tokenizer.json")
    release = au / "chronos_v4_manifest.json"
    release_hash = (au / "chronos_v4_manifest.sha256").read_text().split()[0]
    manifest = read(checked(release, release_hash))
    need(
        manifest["version"] == 4 and manifest["banned_name_hits"] == 0 and manifest["max_length"] == LIMIT,
        "v4 manifest",
    )
    wb = w / "bundle"
    checked(wb / "manifest.json", pins["bundle/manifest.json"])
    hashes = {}

    def bind(folder, fname, ref):
        path = checked(folder / fname, ref[fname])
        hashes[fname] = ref[fname]
        return path

    def original(fname):
        return bind(wb, fname, read(wb / "manifest.json")["hashes"])

    def v4(fname):
        return bind(au, fname, manifest["sha256"])

    def source(code, fname):
        folder = mission(code)
        receipt = {
            "y": "chronos_full3181_receipt.json",
            "ak_deep": "deep_agent_receipt.json",
            "ag_multifamily": "chronos_multifamily_receipt.json",
        }[code]
        return rows(bind(folder, fname, read(folder / receipt)["sha256"]))

    graph = aliases()
    archive = read(original("archive.json"))
    ev = list(rows(original("evaluation.jsonl"))) + extra_panel(hashes)
    used = set(archive)
    data = []
    for fname in DATASETS:
        path = v4(fname)
        text = path.read_text()
        scan(text)
        used.update("NCT" + i for i in NCT.findall(text))
        data.append(list(rows(path)))
    sft, pairs, env = data
    for kind, part in zip(("sft", "offline", "online"), data, strict=True):
        need(
            len(part) == len({r["id"] for r in part}) == manifest[kind]["count"] and part,
            "incomplete release",
        )
    ak = mission("ak_deep")
    bank = bind(ak, "teacher_rollouts.jsonl", read(ak / "deep_agent_receipt.json")["sha256"])
    by_id = {r["id"]: r for r in rows(bank) if r["draw"] == 0}
    tasks = []
    for r in env:
        validate_source(r, graph, archive)
        t = by_id[r["endpoint_key"]]
        used.update("NCT" + i for i in NCT.findall(dump(t["messages"][1:-1])))
        tasks.append(replay(tok, r, t))
    from inkling_core import WC
    from policy_pairs import extra, recover

    flags = recover(pairs, source)
    controls, additions = extra(tok, source, archive, graph, used, scan)
    flags.update(additions)
    need(set(flags) == WC, "missing policy coverage")
    panels = separation(used, graph, ev, manifest["leakage"]["splits"])
    for f in (
        *SCRIPTS,
        "policy_pairs.py",
        "pack_inkling.py",
    ):
        scan(f + "\n" + (WS / f).read_text())
    native = "native/ft-inkling/"
    lengths = read(v4(native + "lengths.json"))
    need(
        lengths["tokenizer_sha256"] == TOKENIZER_SHA
        and lengths["revision"] == REVISION
        and lengths["eos_id"] == EOS
        and lengths["all"]["truncated"] == lengths["all"]["over_limit"] == 0,
        "native revision",
    )
    shaped = model_check(meta)
    supervised = trajectories(tok, sft, rows(v4(native + "sft.jsonl")), True, graph, archive)
    contrasts = trajectories(tok, pairs, rows(v4(native + "offline.jsonl")), False, graph, archive)
    evaluation = clinical(tok, ev)
    general = retention(tok, original("retention.jsonl"))

    def summary(items):
        lens = [len(r["ids"]) for r in items]
        return dict(n=len(lens), tokens=sum(lens), max=max(lens))

    summary_data = dict(
        sft=summary(supervised),
        offline=summary([t for r in contrasts for t in r["paths"]]),
        clinical=summary(evaluation),
        retention=summary(general),
        replay=dict(
            n=len(tasks),
            bound_tokens=sum(t["bound"] for t in tasks),
            max=max(t["bound"] for t in tasks),
            tool_replies=sum(len(t["observations"]) for t in tasks),
        ),
    )
    for k in ["sft", "offline"]:
        need(all(v == lengths[k][f] for f, v in summary_data[k].items()), "length mismatch")
    contrasts.extend(controls)
    summary_data["offline"] = summary([t for r in contrasts for t in r["paths"]])
    need(digest(release) == release_hash, "source changed during compilation")
    stats = dict(
        seed_variation="per-example answer permutations, fixed model",
        retention="fixed 256 MMLU questions",
        stage2="frozen SFT reference contrasts then fresh policy draws over dated replay",
        v4_pairs=len(pairs),
        extra_local_controls=len(controls),
        policy_counts=flags,
        post_dec3_rows=panels.get(POST, {}).get("rows", 0),
        model=MODEL,
        revision=REVISION,
        tokenizer_sha256=TOKENIZER_SHA,
        eos=EOS,
        lora=shaped,
        max_length=LIMIT,
        maximum=max(t["max"] for t in summary_data.values()),
        truncated=0,
        lengths=summary_data,
        modes=Counter(r["mode"] for r in sft),
        sources=Counter(r["source"] for r in sft),
        pairs=len(contrasts),
        tags=Counter(tag for r in pairs for tag in r["tags"] if not tag.startswith("WC-"))
        + Counter(wc_violation=len(controls)),
        panels=panels,
        evaluation_seeds=SEEDS,
        letters=[one(tok, c) for c in "ABCD"],
        protected_ids_checked=len(used),
        v4_sha256=digest(au / "chronos_v4_manifest.json"),
        am=manifest.get("am") or next((v for k, v in manifest.items() if k.endswith("_am")), "verified"),
        hashes=hashes,
        code={f: digest(WS / f) for f in SCRIPTS},
        secret_hits=0,
        restricted_name_hits=0,
    )
    need(
        stats["maximum"] <= LIMIT
        and stats["modes"].keys() == {"agent", "closed_book", "evidence_selective"},
        "recipe",
    )

    def write(z, name, content):
        info = zipfile.ZipInfo(name)
        z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=2)

    scan(dump(stats))
    with zipfile.ZipFile(dest, "w") as z:
        for f in SCRIPTS:
            write(z, f, (WS / f).read_bytes())
        write(z, "manifest.json", dump(stats))
        for name, part in [
            ("sft", supervised),
            ("offline", contrasts),
            ("online", tasks),
            ("eval", evaluation),
            ("general", general),
        ]:
            write(z, name + ".jsonl", "".join(dump(x) + "\n" for x in part))
    return stats


if __name__ == "__main__":
    os.umask(0o077)
    build(Path(sys.argv[1]))
