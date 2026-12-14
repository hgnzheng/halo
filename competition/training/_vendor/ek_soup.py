"""Interpolate only the 96 attention weights. Retain the original packed experts."""

import json
import os
from pathlib import Path
import shutil
import sys

GRID = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.65, 0.35, 0.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.25, 0.25),
    (0.4, 0.3, 0.3),
    (0.34, 0.33, 0.33),
    (0.25, 0.25, 0.5),
    (0.2, 0.4, 0.4),
)
PARENTS = ("sft", "grpo1", "grpo2")


def merge(base, parents, dest, index):
    import torch
    from safetensors import safe_open
    from ek_halo import load, need

    need(3 <= index < len(GRID) and len(parents) == 3, "invalid mixture")
    targets = {f"model.layers.{i}.self_attn.{p}_proj.weight" for i in range(24) for p in "qkvo"}

    def layout(root):
        path = root / "model.safetensors.index.json"
        mapping = (
            load(path)["weight_map"]
            if path.exists()
            else dict.fromkeys(targets, "model.safetensors")
        )
        need(all(Path(mapping[t]).name == mapping[t] for t in targets), "invalid shard")
        return mapping

    original = layout(base)
    layouts = [layout(p) for p in parents]
    need(
        load(base / "config.json")["quantization_config"]["quant_method"] == "mxfp4", "base format"
    )
    dest.mkdir()
    for f in base.iterdir():
        if f.is_file():
            shutil.copyfile(f, dest / f.name)
    seen = set()
    for name in sorted({original[t] for t in targets}):
        with (dest / name).open("r+b") as dst:
            size = int.from_bytes(dst.read(8), "little")
            header = json.loads(dst.read(size))
            for key in sorted(targets.intersection(header)):
                spec = header[key]
                need(spec["dtype"] == "BF16" and key not in seen, "unexpected attention layout")
                seen.add(key)
                acc = torch.zeros(spec["shape"], dtype=torch.float32)
                for parent, mapping, weight in zip(parents, layouts, GRID[index], strict=True):
                    with safe_open(parent / mapping[key], framework="pt", device="cpu") as src:
                        t = src.get_tensor(key)
                        need(t.dtype == torch.bfloat16 and t.shape == acc.shape, "parent layout")
                        acc.add_(t.float(), alpha=weight)
                value = acc.bfloat16()
                need(torch.isfinite(value).all().item(), "nonfinite mixture")
                raw = value.view(torch.uint8).numpy().tobytes()
                lo, hi = spec["data_offsets"]
                dst.seek(8 + size + lo)
                need(hi - lo == len(raw) == dst.write(raw), "short write")
                dst.seek(8 + size + lo)
                need(dst.read(len(raw)) == raw, "mixture readback")
    need(seen == targets, "incomplete mixture")


if __name__ == "__main__":
    base_dir = Path(os.environ.get("TRAINING_BASE_DIR", "/base"))
    job_dir = Path(os.environ.get("TRAINING_JOB_DIR", "/job"))
    cand_dir = Path(os.environ.get("TRAINING_CANDIDATE_DIR", "/candidate"))
    merge(
        base_dir,
        [job_dir / p / "merged" for p in PARENTS],
        cand_dir / "merged",
        int(sys.argv[1]),
    )
