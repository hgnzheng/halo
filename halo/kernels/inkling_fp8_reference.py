"""CPU reference for the FP8 row scales shared by dense and expert weights."""

import torch


def quantize_rows_cpu(x):
    peak = x.float().abs().amax(1)
    scale = torch.where(peak == 0, 1.0, (peak / 448.0).clamp_min(torch.finfo(torch.float32).tiny))
    return (x.float() * scale.reciprocal()[:, None]).to(torch.float8_e4m3fn), scale
