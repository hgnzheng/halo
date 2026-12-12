"""Single-group expert division keeps gradient values and sweep semantics."""

from types import SimpleNamespace

import pytest
import torch

from halo.trainers.parallelism.grad_sync import GradientSyncMixin


class _Host(GradientSyncMixin):
    def __init__(self, dtype, divisor):
        self.model = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(9, dtype=dtype)) for _ in range(3)])
        self.state = SimpleNamespace(global_step=0)
        self._ep_config = SimpleNamespace(
            runs_post_backward_sweep=True,
            sweep_reduces_across_replicas=False,
            stage_world_size=divisor,
            expert_tp_size=1,
        )

    def _top_level_model(self):
        return self.model

    def _get_sharded_expert_param_ids(self):
        return {id(self.model[0]), id(self.model[1])}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("divisor", [1, 2, 8, 3])
def test_expert_division_preserves_values_membership_and_once_only(monkeypatch, dtype, divisor):
    values = torch.tensor([0.0, -0.0, 1.0, -1.0, 0.1, -0.1, 1e-30, 1e30, float("inf")], dtype=dtype)
    outputs = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("HALO_OPT_FOREACH_EXPERT_DIV", enabled)
        host = _Host(dtype, divisor)
        host.model[0].grad = values.clone()
        host.model[2].grad = values.clone()
        host._run_deferred_grad_sweep()
        outputs.append(host.model[0].grad.clone())
        assert host.model[1].grad is None
        torch.testing.assert_close(host.model[2].grad, values, rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="ran twice"):
            host._run_deferred_grad_sweep()
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
