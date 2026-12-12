"""Compare collator-selected predictions with the shifted labels at the loss."""

from types import SimpleNamespace

import pytest
import torch
from accelerate.data_loader import DataLoaderShard

from halo.model_loading.liger.supervised_rows import collate_with_rows, compact_supervised_rows, shifted_targets
from halo.trainers.loop.dataloaders import DataParallelLoaderMixin
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.repo import probe_findings


@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("padded", [False, True])
def test_prediction_rows_and_gradient(shifted, empty, padded):
    labels = torch.tensor([[1, 2, -100, 4], [5, -100, 7, 8]])
    if empty:
        labels.fill_(-100)
    mask = torch.ones_like(labels)
    if padded:
        mask[1, -1] = 0
        labels[1, -1] = -100
    targets = labels.roll(1, 1) if shifted else None
    batch = collate_with_rows(dict, {"labels": labels, "shift_labels": targets, "attention_mask": mask})
    assert batch["_nemotron_unpadded"] is not padded
    x = torch.randn(2, 4, 17, requires_grad=True)
    y, _, selected = compact_supervised_rows(x, labels, targets, batch["_nemotron_rows"], allow_empty=True)
    expected = shifted_targets(labels, targets)
    valid = expected != -100
    assert torch.equal(selected, expected[valid])
    assert torch.equal(y, x[valid])
    y.sum().backward()
    assert torch.equal(x.grad, valid.unsqueeze(-1).expand_as(x))


def test_local_train_loader_preserves_collator_and_dispatch_fallback(monkeypatch):
    trainer = DistributedSFTTrainer.__new__(DistributedSFTTrainer)
    trainer.model = SimpleNamespace(_nemotron_completion_loss=True)
    trainer.train_dataset = [{"labels": torch.tensor([5, 6, -100, 9])}]
    trainer.args = SimpleNamespace(dataloader_pin_memory=True)
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False, is_pp_mode=False)
    trainer.accelerator = SimpleNamespace(dispatch_batches=False)
    trainer.data_collator = torch.utils.data.default_collate

    def loader(self):
        return DataLoaderShard(self.train_dataset, device=torch.device("cpu"), collate_fn=self.data_collator)

    monkeypatch.setattr(DataParallelLoaderMixin, "get_train_dataloader", loader)
    local = trainer.get_train_dataloader()
    assert local._non_blocking
    assert next(iter(local))["_nemotron_rows"].tolist() == [0, 2]
    assert trainer.data_collator is torch.utils.data.default_collate
    trainer.accelerator.dispatch_batches = True
    assert "_nemotron_rows" not in next(iter(trainer.get_train_dataloader()))


def test_sum_head_matches_liger_without_scalar_reads():
    script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from unittest.mock import patch
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.model_loading.liger.sum_head import sum_head
from halo.models.head_transform import HeadTransform
torch.manual_seed(17)
x = torch.randn(13, 41, dtype=torch.bfloat16, requires_grad=True)
head = torch.nn.Linear(41, 271, bias=False, dtype=x.dtype)
targets = torch.randint(0, 271, (13,))
targets[::4] = -100
def run(fn, scale):
    loss, tokens = fn(head, HeadTransform(), x, targets)
    return loss, tokens, *torch.autograd.grad(loss * scale, (x, head.weight))
for scale in (1.0, 0.00137):
    expected = run(fused_head_ce_sum, scale)
    with patch.object(torch.Tensor, "item", side_effect=AssertionError), patch.object(torch, "equal", side_effect=AssertionError):
        actual = run(sum_head, scale)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
print("SUM_FINDINGS:")
"""
    assert probe_findings(script, "SUM_FINDINGS:") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
