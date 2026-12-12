"""Exercise the grouped ABI on the H100 host with empty experts and an unaligned output width."""

import argparse

import torch

from halo.env import nemotron_fp8_enabled
from halo.kernels.ep8_fp8 import ExpertFP8
from halo.kernels.grouped_mm import grouped_mm


def probe():
    if not nemotron_fp8_enabled():
        raise RuntimeError("Set HALO_NEMOTRON_FP8=1 to run the FP8 probe")
    torch.manual_seed(73)
    counts = torch.tensor([127, 0, 255, 130], device="cuda", dtype=torch.int32)
    ends = counts.cumsum(0, dtype=torch.int32)
    x = torch.randn(512, 256, device="cuda", dtype=torch.bfloat16).requires_grad_()
    w = torch.nn.Parameter(torch.randn(4, 256, 192, device="cuda", dtype=torch.bfloat16) * 0.05)
    dy = torch.randn(512, 192, device="cuda", dtype=torch.bfloat16)
    for step in range(2):
        y = ExpertFP8.apply(x, w, ends, True)
        ref = grouped_mm(x, w, offs=ends)
        for name, value, oracle in zip(
            ("y", "dx", "dw"),
            (y, *torch.autograd.grad(y, (x, w), dy)),
            (ref, *torch.autograd.grad(ref, (x, w), dy)),
            strict=True,
        ):
            rel = (value.float() - oracle.float()).norm() / oracle.float().norm().clamp_min(1.0e-10)
            print(f"step={step} {name} relative_l2={rel.item():.6g}", flush=True)
            if not torch.isfinite(rel) or rel > 0.065:
                raise RuntimeError(f"DeepGEMM {name} parity failed")
        with torch.no_grad():
            w.neg_()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    probe()


if __name__ == "__main__":
    main()
