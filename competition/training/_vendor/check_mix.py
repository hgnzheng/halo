"""96 BF16 Q/K/V/O keys, packed bytes and a router in a small CPU checkpoint."""

import os
import tempfile
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from ek_soup import merge
from ek_halo import save, need


def test():
    scratch = os.environ.get("TRAINING_SCRATCH_DIR", "/scratch")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        root = Path(tmp)
        base = root / "base"
        parents = [root / f"p{i}" for i in range(3)]
        name = "model.safetensors"
        targets = {f"model.layers.{i}.self_attn.{p}_proj.weight" for i in range(24) for p in "qkvo"}
        for i, folder in enumerate([base, *parents]):
            folder.mkdir()
            state = {k: torch.full((4, 4), float(i), dtype=torch.bfloat16) for k in targets}
            state["expert_blocks"] = torch.tensor([i, 255], dtype=torch.uint8)
            state["router"] = torch.tensor([i], dtype=torch.bfloat16)
            save_file(state, folder / name)
            save(
                folder / "model.safetensors.index.json", dict(weight_map=dict.fromkeys(state, name))
            )
        save(base / "config.json", dict(quantization_config=dict(quant_method="mxfp4")))
        merge(base, parents, root / "out", 5)
        result = load_file(root / "out" / name)
        need(all((result[k] == 1.75).all() for k in targets), "mix weights")
        need(
            result["expert_blocks"].tolist() == [0, 255] and result["router"].item() == 0,
            "frozen bytes",
        )
        return dict(targets=len(targets), packed_unchanged=True, router_unchanged=True)


if __name__ == "__main__":
    print(test())
