"""CPU checkpoint inspection, router hash verification, and simplex interpolation.

Used by ``eq_worker.py export`` to stream-merge LoRA adapters and interpolate
checkpoints one safetensors shard at a time without modifying frozen routers.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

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
ROUTERS = frozenset(
    f"model.language_model.layers.{i}.router.{leaf}"
    for i in range(30)
    for leaf in ("proj.weight", "scale", "per_expert_scale")
)
ADAPTER = "adapter_model.safetensors"
MODEL = "model.safetensors"
INDEX = MODEL + ".index.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def decode(data):
    return json.loads(data, object_pairs_hook=unique)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


class Checkpoint:
    """Safetensors checkpoint header index and lazy shard reader."""

    def __init__(self, root):
        from safetensors import safe_open

        self.root = Path(root)
        files = [f for f in (ADAPTER, MODEL, INDEX) if (self.root / f).is_file()]
        require(len(files) == 1, "expected one adapter, single model or shard index")
        self.kind = "lora" if files[0] == ADAPTER else "full"
        self.config_name = "adapter_config.json" if self.kind == "lora" else "config.json"
        config = self.root / self.config_name
        self.config = decode(config.read_bytes()) if config.exists() else {}
        require(isinstance(self.config, dict), "invalid model config")
        require(not self.config.get("quantization_config"), "quantized checkpoints unsupported")
        self.manifest = [self.config_name] if config.exists() else []
        mapping = None
        if files[0] == INDEX:
            self.manifest.append(INDEX)
            mapping = decode((self.root / INDEX).read_bytes())["weight_map"]
            require(isinstance(mapping, dict) and mapping, "empty shard map")
            files = sorted(set(mapping.values()))
        self.manifest.extend(files)
        self.layout, self.spec, self.shards = {}, {}, {}
        for name in files:
            require(re.fullmatch(r"[\w.-]+\.safetensors", name), "unsafe shard name")
            with safe_open(self.root / name, framework="pt", device="cpu") as handle:
                keys = self.shards[name] = sorted(handle.keys())
                require(keys, "empty shard")
                for key in keys:
                    require(key not in self.layout, "duplicate tensor")
                    self.layout[key] = name
                    sl = handle.get_slice(key)
                    self.spec[key] = (sl.get_shape(), sl.get_dtype())
        require(mapping is None or self.layout == mapping, "shard map mismatch")

    def hashes(self):
        return {name: digest(self.root / name) for name in self.manifest}

    @contextmanager
    def reader(self, keys):
        """Map each relevant input shard once per output shard."""
        from safetensors import safe_open

        with ExitStack() as stack:
            handles = {
                name: stack.enter_context(safe_open(self.root / name, framework="pt", device="cpu"))
                for name in sorted({self.layout[k] for k in keys})
            }
            yield lambda k: handles[self.layout[k]].get_tensor(k)

    def get(self, key):
        from safetensors import safe_open

        with safe_open(self.root / self.layout[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)


def tensor_hash(t):
    import torch

    return sha(memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy()))


def router_hashes(base):
    import torch

    require(
        base.kind == "full" and {k for k in base.layout if "router" in k.lower()} == ROUTERS,
        "expected all 90 canonical router tensors",
    )
    hashes = {}
    with base.reader(ROUTERS) as get:
        for key in sorted(ROUTERS):
            t = get(key)
            require(t.numel() and torch.isfinite(t).all().item(), "invalid base router")
            hashes[key] = tensor_hash(t)
    return hashes


def interpolate(key, tensors, weights, delta, frozen):
    import torch

    first = tensors[0]
    if first.is_floating_point():
        require(
            first.dtype in (torch.float16, torch.float32, torch.float64, torch.bfloat16),
            "unsupported floating dtype",
        )
        require(all(torch.isfinite(t).all().item() for t in tensors), "nonfinite parameter")
    if frozen or not first.is_floating_point():
        require(
            all(tensor_hash(t) == tensor_hash(first) for t in tensors[1:]), "inconsistent frozen tensor"
        )
        return first
    precision = torch.float64 if first.dtype == torch.float64 else torch.float32
    if delta:
        if ".lora_A." in key:
            return torch.cat(tensors, dim=0)
        result = torch.cat([t.to(precision) * w for t, w in zip(tensors, weights)], dim=1)
    else:
        result = torch.zeros_like(first, dtype=precision)
        for t, w in zip(tensors, weights, strict=True):
            if w:
                result += t.to(precision) * w
    result = result.to(first.dtype)
    require(torch.isfinite(result).all().item(), "nonfinite merged parameter")
    return result
