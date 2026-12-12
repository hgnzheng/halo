"""Lightning projection and gradient launchers. Convolution and normalization bracket the unchanged scan."""

import torch

from halo.kernels.cuda_nvrtc.runtime import warmed


def projection(p, w, b, dt, ids, y, delta, limits):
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
    module.launch(
        "conv",
        p.size(0) * p.size(1) * 25,
        256,
        (p, w, b, dt, ids, y, delta, p.size(1), int(dt.dtype == torch.float32), *map(float, limits)),
    )
    return module


def projection_grad(module, p, w, b, dt, ids, dy, dg, ds, limits):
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
            dy.contiguous(),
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
    dw, db, ddt = parts.sum(0).split((24576, 6144, 64))
    return dp, dw.view(4, -1).T.contiguous().to(w.dtype), db.to(b.dtype), ddt.bfloat16().to(dt.dtype), None, None
