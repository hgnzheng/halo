"""The Muse launch shares scalars only within a single optimizer group and parameter step."""

from io import BytesIO

import pytest
import torch

from halo.optimizers import adamw_bf16 as adam


def test_packed_step_scalars_and_offsets(monkeypatch):
    group = {"betas": (0.9, 0.999), "lr": 1e-5, "eps": 1e-8, "weight_decay": 0.0}
    cache = {}
    updates = []
    for i in range(259):
        p = torch.nn.Parameter(torch.randn(32, dtype=torch.bfloat16))
        p.grad = torch.randn_like(p)
        state = {"step": 2 if i % 2 else 71, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)}
        name = f"layer.{i}"
        update = adam._fused_update(p, name, state, group, cache)
        uncached = adam._fused_update(p, name, state, group)
        assert update.hparams == uncached.hparams and update.seed == uncached.seed
        assert update.hparams is cache[state["step"]]
        updates.append(update)
    assert set(cache) == {2, 71}
    empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *args, **kw: empty(*args, **(kw | {"pin_memory": False})))
    monkeypatch.setattr(adam, "_tensors_per_launch", lambda _: 1)
    widths = []

    def check(batch, idx, hp, programs, scale, skip, width):
        ri, rh, n = adam._launch_tables(batch)
        assert torch.equal(idx, ri) and torch.equal(hp, rh) and programs == n
        assert idx.untyped_storage().data_ptr() == hp.untyped_storage().data_ptr()
        assert scale.item() == 0.25 and skip.item()
        widths.append(width)

    monkeypatch.setattr(adam, "_launch_fused", check)
    for group_updates in (updates[:256], updates[256:]):
        adam._fused_adam_bf16_step(group_updates, torch.tensor(0.25), torch.tensor(True))
    assert widths == [256, 4]


def test_dormant_moments_skip_and_resume():
    torch.manual_seed(42)
    initial = torch.randn(2, 32, dtype=torch.bfloat16)

    def build(values, packed):
        params = [torch.nn.Parameter(v.clone()) for v in values]
        opt = adam.AdamWBF16([{"params": params, "param_names": ["text", "vision"]}], use_triton=False)
        opt._muse_packed = packed
        return params, opt

    params, opt = build(initial, True)
    control, reference = build(initial, False)
    # Skip first creation and the first attempt to activate the dormant parameter.
    for step, (active, skip) in enumerate(
        ((False, True), (False, False), (True, True), (False, False), (True, False))
    ):
        grad = torch.randn_like(initial)
        for i, (p, q) in enumerate(zip(params, control, strict=True)):
            p.grad = q.grad = grad[i] if active or not i else None
        opt.skip_next_step_if(torch.tensor(skip))
        opt.step()
        opt.settle_step(skipped=skip)
        if not skip:
            reference.step()
        if not step:
            assert not opt.state
            continue
        if step < 4:
            assert set(opt.state[params[1]]) == {"step"}
        saved = opt.state_dict()
        expected = reference.state_dict()
        for i, (p, q) in enumerate(zip(params, control, strict=True)):
            assert torch.equal(p, q)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(saved["state"][i][key], expected["state"][i][key], atol=0, rtol=0)
        if step == 3:
            assert set(opt.state[params[1]]) == {"step"}
            resumed, restored = build(params, True)
            # Loading the in-memory dictionary directly can alias the live optimizer's moments.
            stream = BytesIO()
            torch.save(saved, stream)
            stream.seek(0)
            restored.load_state_dict(torch.load(stream, weights_only=True))
            assert restored.state[resumed[0]]["exp_avg"].data_ptr() != opt.state[params[0]]["exp_avg"].data_ptr()
        elif step == 4:
            for p, g in zip(resumed, grad, strict=True):
                p.grad = g
            restored.step()
            for p, q in zip(params, resumed, strict=True):
                assert torch.equal(p, q)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
