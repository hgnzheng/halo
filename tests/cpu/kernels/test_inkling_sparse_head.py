"""Completion-only loss and hidden gradients for changing masks and accumulation denominators."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.inkling_chunked_head import LabelRows, chunked_head


@pytest.mark.parametrize("num_items", [None, 29, torch.tensor(31)])
@pytest.mark.parametrize("period", [0, 1, 3, 9])
def test_queued_rows_match_dense_softcap(num_items, period):
    torch.manual_seed(43)
    x = torch.randn(3, 11, 7, requires_grad=True)
    weight = torch.randn(24, 7)
    labels = torch.randint(0, 19, (3, 11))
    if period:
        labels[:, ::period] = -100
    targets = F.pad(labels, (0, 1), value=-100)[:, 1:]
    rows = LabelRows(targets)
    active = targets != -100
    torch.testing.assert_close(rows.indices(), active.reshape(-1).nonzero().flatten())
    loss, acc, entropy = chunked_head(x, weight, targets, 19, 7.0, num_items, chunk=4, rows=rows)
    logits = 7.0 * torch.tanh(F.linear(x, weight)[:, :, :19] / 7.0)
    ref = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum")
    ref = ref / (active.sum() if num_items is None else num_items)
    accuracy = (logits.argmax(-1) == targets).sum() / active.sum().clamp_min(1)
    expected_entropy = -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)[active].sum()
    torch.testing.assert_close(loss, ref, equal_nan=True)
    torch.testing.assert_close(acc, accuracy)
    torch.testing.assert_close(entropy, expected_entropy)
    assert not acc.requires_grad and not entropy.requires_grad
    dx = torch.autograd.grad(1.25 * loss, x)[0]
    torch.testing.assert_close(dx, torch.autograd.grad(1.25 * ref, x)[0])
    assert not dx[~active].count_nonzero()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
