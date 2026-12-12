"""Hopper kernels with optional bitwise checks against the original operators."""

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from halo.env import env_flag


def enabled(x, *, normalization=False):
    return (
        x.is_cuda
        and (x.dtype == torch.bfloat16 or (normalization and x.dtype == torch.float32))
        and x.numel() > 0
        and x.shape[-1] == 2688
        and torch.cuda.get_device_capability(x.device) == (9, 0)
        and env_flag("HALO_NEMOTRON_QUACK", True)
    )


def check_exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


def norm(x, weight, eps):
    from quack.rmsnorm import rmsnorm  # noqa: PLC0415 - optional native Hopper dependency

    y = rmsnorm(x, weight, eps=eps, out_dtype=x.dtype)
    if env_flag("HALO_NEMOTRON_QUACK_CHECK", False):
        with torch.enable_grad():
            probe = x.detach().requires_grad_()
            w = weight.detach().requires_grad_()
            z = probe.float()
            expected = (w.float() * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps))).to(x.dtype)
            check_exact(y, expected)
            result = rmsnorm(probe, w, eps=eps, out_dtype=x.dtype)
            grad = torch.ones_like(result)
            check_exact(torch.autograd.grad(result, (probe, w), grad), torch.autograd.grad(expected, (probe, w), grad))
    return y


def head_sum(head, transform, rows, targets, *, reference):
    from quack.linear_cross_entropy import (  # noqa: PLC0415
        chunked_linear_cross_entropy,
    )

    weight, _ = transform.kept_rows(head.weight, head.bias)
    x = transform.scale_hidden(rows)
    if transform.logit_scale is not None:
        x = x * transform.logit_scale
    # The scaled-exp kernel handles partial tiles. Pad with ignored targets
    # for the installed library's ordinary path, which needs M divisible by 8.
    n = x.size(0)
    pad = (-n) % 8

    def compute(x, weight):
        return chunked_linear_cross_entropy(
            F.pad(x, (0, 0, 0, pad)) if pad else x,
            weight,
            F.pad(targets, (0, pad), value=-100) if pad else targets,
            chunk_size=1024,
            ignore_index=-100,
            reduction="sum",
            tuned=False,
        )

    loss = compute(x, weight)
    # Quack returns no predictions. Preserve TRL token accuracy with bounded
    # workspace and no second autograd graph.
    with torch.no_grad():
        predicted = torch.cat([F.linear(chunk, weight).argmax(-1) for chunk in x.split(1024)])
    if env_flag("HALO_NEMOTRON_QUACK_CHECK", False):
        # Both libraries can scale saved gradients in place. Check an independent graph.
        with torch.enable_grad():
            probe = rows.detach().requires_grad_()
            w = head.weight.detach().requires_grad_()
            expected, ids = reference(SimpleNamespace(weight=w, bias=None), transform, probe, targets)
            check_exact(loss, expected)
            check_exact(predicted[targets != -100], ids.reshape(-1)[targets != -100])
            scaled = transform.scale_hidden(probe)
            if transform.logit_scale is not None:
                scaled = scaled * transform.logit_scale
            got = compute(scaled, transform.kept_rows(w, None)[0])
            check_exact(torch.autograd.grad(got, (probe, w)), torch.autograd.grad(expected, (probe, w)))
    return loss, predicted
