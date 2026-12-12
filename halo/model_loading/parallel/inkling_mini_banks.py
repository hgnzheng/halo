"""Replace the materialized EP1 Mini experts only after checking every BF16 weight."""

import logging
import re

import torch
from safetensors import safe_open

from halo.checkpoint.reading import resolve_checkpoint_weights
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels import inkling_mini
from halo.kernels.inkling_fast_packed_gemm import prepack
from halo.kernels.inkling_packed_mm import decode_expert


def _tables(device, factor):
    byte = torch.arange(256, dtype=torch.uint8, device=device)
    e4m3 = byte.view(torch.float8_e4m3fn).float()
    if factor is None:
        return (torch.exp2(byte.float() - 127)[:, None] * e4m3[None, :]).bfloat16().unsqueeze(0)
    pos = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    values = torch.cat((pos, -pos))
    return ((values * e4m3[:, None])[None, :, :] * factor[:, None, None]).bfloat16()


def _matches(weight, data, scales, table, fp4):
    for e in range(data.shape[0]):
        decoded = decode_expert(data[e], scales[e], table[e if fp4 else 0], fp4)
        if not torch.equal(decoded.view(torch.int16), weight[e].T.view(torch.int16)):
            return False
    return True


def _release_order(t, gate):
    if not gate:
        return t.contiguous()
    # Disk w13 alternates gate and up. The EP layer projects contiguous halves.
    e, n, k = t.shape
    return t.view(torch.uint8).reshape(e, n // 2, 2, k).transpose(1, 2).reshape(e, n, k).contiguous().view(t.dtype)


def _install_slot(layer, name, read):
    weight = getattr(layer, name)
    if weight.dtype != torch.bfloat16:
        raise ValueError("EP1 packed experts require the reference BF16 base weights")
    gate = name == "gate_up_proj"
    data = _release_order(read(""), gate).to(weight.device)
    scales = _release_order(read("_scale"), gate).to(weight.device)
    fp4 = data.dtype == torch.uint8
    expected = (torch.uint8, torch.float8_e4m3fn) if fp4 else (torch.float8_e4m3fn, torch.uint8)
    if (data.dtype, scales.dtype) != expected:
        raise ValueError("Unsupported Inkling expert code or scale dtype")
    e, n, k = data.shape
    k *= 2 if fp4 else 1
    if weight.shape != (e, k, n) or scales.shape != (e, n, k // (16 if fp4 else 32)):
        raise ValueError("Release shape differs from the instantiated Mini expert matrix")
    factor = None
    if fp4:
        amax = read("_amax").to(weight.device)
        denom = read("_outer_scale_denominator").to(weight.device)
        if amax.shape != (e,) or denom.numel() != 1:
            raise ValueError("Expected one amax per expert and one denominator")
        # from_pretrained may cast source sidecars to the destination parameter dtype.
        factors = (amax.bfloat16().float() / denom.bfloat16().float(), amax.float() / denom.float())
    else:
        factors = (None,)
    for factor in factors:
        table = _tables(weight.device, factor)
        if _matches(weight, data, scales, table, fp4):
            break
    else:
        raise ValueError(f"Release decode differs from the loaded {name} BF16 bits")
    tiled = inkling_mini.options.packed_gemm == "sm90_v2"
    if tiled:
        bank = prepack(data, scales, factor)
        data, scales = bank.codes, bank.scales
    delattr(layer, name)
    layer.register_buffer(name + "_frozen_data", data, persistent=False)
    layer.register_buffer(name + "_frozen_scales", scales, persistent=False)
    if factor is not None:
        # Protect the verified FP32 bits if a parent later casts floating buffers to BF16.
        layer.register_buffer(name + "_frozen_global", factor.view(torch.int32) if tiled else factor, persistent=False)
    if not tiled:
        layer.register_buffer(name + "_decode_table", table, persistent=False)
    layer._mini_tiled = tiled
    layer._frozen_formats[name] = "nvfp4" if fp4 else "mxfp8"


@torch.no_grad()
def install_mini_banks(model, path):
    weights = resolve_checkpoint_weights(path)
    seen = set()
    for path_name, layer in model.named_modules():
        if not isinstance(layer, EPInkling2LoopMoELayer):
            continue
        match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp$", path_name)
        if match is None or not layer._use_grouped_mm or layer.ep_size != 1:
            raise ValueError(f"Unsupported Mini expert module at {path_name}")
        index = int(match[1])
        seen.add(index)
        layer._frozen_formats = {}
        for slot in layer.FAMILY.frozen_expert_slots:
            key = f"model.llm.layers.{index}.mlp.experts.{slot.hub_stem}"

            def read(suffix, key=key):
                full = key + suffix
                with safe_open(weights.path(weights.weight_map[full]), framework="pt") as f:
                    return f.get_tensor(full)

            _install_slot(layer, slot.weight, read)
    if seen != set(range(24)):
        raise ValueError(f"Expected 24 physical Mini expert layers, found {sorted(seen)}")
    if inkling_mini.options.packed_gemm == "sm90_v2":
        logging.getLogger(__name__).info("Installed sm90_v2 packed banks on %d layers", len(seen))
