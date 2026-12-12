"""Score full-precision reference-kit recordings for the fixed 25-step Mini ladder."""

import ast
import json
import math
import re
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_record(r):
    require(
        r["world_size"] == 1 and isinstance(r["gpu_name"], str) and r["gpu_name"].strip(), "expected one named GPU"
    )
    require(r["num_steps"] == 25 and r["measured_from_step"] == 6, "incomplete timing window")
    require(r["data_verification"]["result"] == "exact match", "data verification failed")
    for field in ("losses", "grad_norms", "step_times_s"):
        values = r[field]
        require(
            len(values) == 25 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values),
            f"missing or nonfinite {field}",
        )
    require(all(v >= 0 for v in r["grad_norms"]) and all(v > 0 for v in r["step_times_s"]), "invalid norm or time")
    for field in ("tokens_per_step_list", "samples_per_step_list"):
        values = r[field]
        require(len(values) == r["num_steps"] and all(type(n) is int and n > 0 for n in values), f"invalid {field}")
    require(len(r["batch_digests"]["0"]) == 25 and all(r["batch_digests"]["0"]), "missing batch digests")
    require(r["stepped_parameters"] == {"0": [240] * 25}, "expected 240 updated adapter tensors per step")
    require(math.isfinite(r["tokens_per_second_per_gpu"]) and r["tokens_per_second_per_gpu"] > 0, "invalid rate")


def compare(actual, ref):
    check_record(actual)
    check_record(ref)
    for key in (
        "batch_digests",
        "layout_digests",
        "order_verification",
        "parameter_steps",
        "versions",
        "gpu_name",
        "tokens_per_step_list",
        "samples_per_step_list",
    ):
        require(actual[key] == ref[key], f"unmatched {key}")
    losses = [abs(a - b) for a, b in zip(actual["losses"], ref["losses"], strict=True)]
    ratios = []
    for a, b in zip(actual["grad_norms"][:5], ref["grad_norms"][:5], strict=True):
        if a == b:
            ratios.append(1.0)
        else:
            ratios.append(max(a, b) / min(a, b) if min(a, b) > 0 else math.inf)
    worst, ratio = max(losses), max(ratios)
    require(
        worst < 0.02 and ratio < 1.5,
        f"max_loss_diff={worst} at step {losses.index(worst) + 1}, max_grad_norm_ratio={ratio} at step {ratios.index(ratio) + 1}",
    )
    return {
        "max_loss_diff": worst,
        "max_early_grad_norm_ratio": ratio,
        "speedup": actual["tokens_per_second_per_gpu"] / ref["tokens_per_second_per_gpu"],
    }


def score(arm, out, base, previous):
    def read(path):
        return json.loads(Path(path).read_text())

    actual, original = read(out / "recording.json"), read(base)
    require(original["halo_commit"] == "12fac07e14228bdd873c2dd06283f4f0325bb36f", "wrong reference revision")
    report = {"rung": arm, "vs_base": compare(actual, original), "vs_previous": compare(actual, read(previous))}
    log = (out / "launch.log").read_text()
    require("original_decoder_visits=48 recomputed_decoder_visits=48" in log, "missing first-step visit counts")
    options = re.findall(r"Inkling Mini kernel options (\{[^\n]+\})", log)
    require(len(options) == 1, "missing or ambiguous startup flags")
    flags = ast.literal_eval(options[0])
    require(
        flags["loop_graph"] == flags["wave5_adam"] == (arm != "A")
        and flags["frozen_bwd"] == (arm == "D")
        and flags["packed_gemm"] == ("sm90_v2" if arm in "CD" else "stock"),
        "wrong rung flags",
    )
    if arm != "A":
        replay = re.search(
            r"Inkling loop replays=(\d+) bypasses=(\d+) last_replay_call=(\d+) training_calls=(\d+)", log
        )
        require(replay is not None and int(replay[1]) > 0, "no actual two-graph replay")
        require(
            int(replay[4]) == actual["num_steps"] and int(replay[3]) >= actual["measured_from_step"],
            "no verified graph replay in the timed step window",
        )
        report.update(replays=int(replay[1]), bypasses=int(replay[2]), last_replay_step=int(replay[3]))
        require("Wave 5 captured (48, 48) decoder visits; fused epilogues=True" in log, "fusion or graph fallback")
        require("Wave 5 AdamW grouped tensors=240" in log, "missing 240-tensor AdamW launch")
    if arm in "CD":
        require("Installed sm90_v2 packed banks on 24 layers" in log, "tiled banks absent")
    if arm == "D":
        require("Inkling frozen grouped FFN backward active" in log, "frozen derivative absent")
    print(json.dumps(report, indent=2))
    (out / "gate.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    arm, directory, base, previous = sys.argv[1:]
    score(arm, Path(directory), base, previous)
