"""Lightning projection and gradient launchers. Convolution and normalization bracket the unchanged scan."""

import torch

from halo.kernels.cuda_nvrtc.runtime import warmed


def projection(p, w, b, dt, ids, delta, limits):
    module = warmed("mamba", p)
    if (
        module is None
        or p.shape[-1] != 10304
        or not p.numel()
        or w.shape != (6144, 4)
        or b.shape != (6144,)
        or dt.shape != (64,)
        or dt.dtype not in (torch.float32, torch.bfloat16)
        or any(t.dtype != torch.bfloat16 for t in (p, w, b))
        or any(not t.is_contiguous() for t in (p, w, b, dt))
        or (ids is not None and (ids.dtype != torch.int32 or ids.shape != p.shape[:2] or not ids.is_contiguous()))
    ):
        return None
    x, key, query = (p.new_empty(*p.shape[:2], width) for width in (4096, 1024, 1024))
    module.launch(
        "conv",
        p.size(0) * p.size(1) * 25,
        256,
        (p, w, b, dt, ids, x, key, query, delta, p.size(1), int(dt.dtype == torch.float32), *map(float, limits)),
    )
    return module, x, key, query


def projection_grad(module, p, w, b, dt, ids, dx, dk, dq, dg, ds, limits):
    batch, length, _ = p.shape
    tiles = (length + 15) // 16
    dp = torch.empty_like(p)
    parts = ds.new_empty((batch * tiles, 30784))
    module.launch(
        "conv_grad",
        batch * tiles * 49,
        128,
        (
            p,
            w,
            b,
            dt,
            ids,
            dx.contiguous(),
            dk.contiguous(),
            dq.contiguous(),
            dg.contiguous(),
            ds.contiguous(),
            dp,
            parts,
            length,
            tiles,
            int(dt.dtype == torch.float32),
            *map(float, limits),
        ),
    )
    # All three gradients round once to BF16, including a time bias stored in FP32.
    dw, db, ddt = parts.sum(0).bfloat16().split((24576, 6144, 64))
    return dp, dw.view(4, -1).T.contiguous(), db, ddt.to(dt.dtype), None, None
