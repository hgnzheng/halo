"""Shape dispatch, memory arbitration and input-gradient storage on CPU."""

from contextlib import ExitStack
from types import SimpleNamespace
from weakref import ref

import pytest
import torch

from halo.callbacks import gradient_checkpointing_plan as planner
from halo.entrypoints import qwen35_execution as execution
from halo.env import env_flag, env_str
from halo.kernels import fp8_expert
from halo.models import qwen35_trunk_graph as trunk


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(execution, "matches_native_conv", lambda device: True)
    monkeypatch.setattr(execution, "warm_training", lambda vote: False)
    monkeypatch.setattr(execution, "rank_min", lambda values: values)
    for name in execution.resolve_qwen35_execution(1024):
        monkeypatch.delenv(name, raising=False)
    text = SimpleNamespace(
        model_type="qwen3_5_moe_text",
        hidden_size=2048,
        num_experts=256,
        moe_intermediate_size=512,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
    )
    parallel = SimpleNamespace(
        ep_group_size=8, tp_size=1, pp_size=1, cp_size=1, expert_tp_size=1, ep_fp32_experts=True, use_grouped_gemm=True
    )
    args = SimpleNamespace(
        max_length=1024,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        torch_compile=False,
        auto_find_batch_size=False,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (70 << 30, 80 << 30))
    monkeypatch.setattr(torch.cuda.memory, "get_per_process_memory_fraction", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_stats", dict)
    return SimpleNamespace(text_config=text), parallel, args


@pytest.mark.parametrize(
    "seq,batch,short,extended",
    [
        (512, 2, True, True),
        (1023, 1, False, True),
        (1024, 1, True, True),
        (1088, 1, False, True),
        (1345, 3, False, False),  # Each sequence needs its own partial state.
        (2048, 1, False, True),
        (2048, 2, False, True),
        (4096, 1, False, True),
        (1024, 7, False, False),
        (2048, 3, False, False),
        (8192, 1, False, False),
    ],
)
@pytest.mark.parametrize("fp8,dx", [(False, False), (True, False), (True, True)])
def test_resolved_flags_and_lifetime(config, monkeypatch, seq, batch, short, extended, fp8, dx):
    args = config[-1]
    args.max_length, args.per_device_train_batch_size = seq, batch
    if fp8:
        monkeypatch.setenv("HALO_OPT_HF_FP8_MOE", "yes")
        monkeypatch.setenv("HALO_OPT_HF_FP8_DISPATCH", "1")
    if dx:
        monkeypatch.setenv("HALO_OPT_HF_FP8_DX", "1")
    with ExitStack() as run:
        execution.configure_qwen35_execution(run, *config, full_text=True)
        assert not env_flag("HALO_CUDA_NVRTC")
        eligible = execution.segment_shape(batch, seq)
        large_batch = batch > 1 and seq * batch >= 4096
        assert env_flag("HALO_OPT_HF_SEGMENTS") == eligible
        assert env_flag("HALO_OPT_HF_CONV_QKV") == (eligible and seq % 64 == 0)
        assert env_flag("HALO_OPT_HF_TWO_CHUNK_EP") == (large_batch and not fp8)
        assert env_flag("HALO_OPT_HF_FLAT_REPLICA_GRADS") == (large_batch or eligible)
        assert env_flag("HALO_OPT_HF_GDN_FUSION") == short
        assert env_flag("HALO_OPT_HF_GDN_TILED") == short
        assert env_flag("HALO_OPT_HF_WIDE_GRAPH") == (short or eligible)
        assert trunk._trunk_input_budget() == (32 if extended else 8) << 20
        assert env_flag("HALO_OPT_HF_LARGE_REPLAY") == extended
        assert env_flag("HALO_OPT_HF_FP8_WEIGHT_CACHE") == (extended and fp8)
        assert not env_flag("HALO_OPT_HF_QUACK_CE")
        assert not env_flag("HALO_OPT_HF_QUACK_RMS")
        assert not env_flag("HALO_OPT_QWEN35_TRITON_RMSNORM")
        assert env_flag("HALO_OPT_HF_FP8_DISPATCH") == fp8
        assert env_flag("HALO_OPT_HF_FP8_MOE") == fp8
        assert env_flag("HALO_OPT_HF_FP8_DX") == dx
    assert env_str("HALO_OPT_HF_GDN_FUSION") is None
    assert env_str("HALO_OPT_HF_SEGMENTS") is None
    assert env_str("HALO_OPT_HF_TWO_CHUNK_EP") is None
    assert env_str("HALO_OPT_HF_FLAT_REPLICA_GRADS") is None
    assert env_str("HALO_OPT_HF_FP8_MOE") == ("yes" if fp8 else None)


@pytest.mark.parametrize("excluded", ["arch", "model", "adapters", "tp", "ep", "grad_accum"])
def test_other_runs_unchanged(config, monkeypatch, excluded):
    model, parallel, args = config
    if excluded == "arch":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    elif excluded == "model":
        model.text_config.model_type = "other"
        del model.text_config.hidden_size
    elif excluded == "tp":
        parallel.tp_size = 2
    elif excluded == "ep":
        parallel.ep_group_size = 4
    elif excluded == "grad_accum":
        args.gradient_accumulation_steps = 2
    with ExitStack() as run:
        execution.configure_qwen35_execution(run, *config, full_text=excluded != "adapters")
        assert env_str("HALO_OPT_HF_GDN_FUSION") is None


def test_rank_veto_and_length_scope(config, monkeypatch):
    cache = execution.segment_graphs
    config[-1].max_length = 6144
    monkeypatch.setattr(execution, "rank_min", lambda values: [0])
    with ExitStack() as run:
        execution.configure_qwen35_execution(run, *config, full_text=True)
        assert not env_flag("HALO_OPT_HF_SEGMENTS")
        assert cache.max_length == 6144
    assert cache.max_length is None


@pytest.mark.parametrize("target", sorted(execution.BF16_TARGETS))
@pytest.mark.parametrize("verdict", ["pass", "local", "peer", "exception"])
@pytest.mark.parametrize("length,override,enabled", [(1024, False, True), (2048, False, False), (2048, True, True)])
def test_conv_vote_is_independent_of_chunk_policy(config, monkeypatch, target, verdict, length, override, enabled):
    config[-1].max_length = length
    if override:
        monkeypatch.setenv("HALO_OPT_HF_GDN_FUSION", "1")
        monkeypatch.setenv("HALO_OPT_HF_GDN_TILED", "1")
    monkeypatch.setattr(execution, "capability", lambda: target)
    probed = []

    def probe(device):
        probed.append(device)
        if verdict == "exception":
            raise RuntimeError("native specialization unavailable")
        return verdict != "local"

    def minimum(values):
        return [0] if probed and verdict == "peer" else values

    monkeypatch.setattr(execution, "matches_native_conv", probe)
    monkeypatch.setattr(execution, "rank_min", minimum)
    with ExitStack() as run:
        execution.configure_qwen35_execution(run, *config, full_text=True)
        assert probed == [torch.device("cuda")]
        assert env_flag("HALO_OPT_HF_CONV_QKV") == (verdict == "pass")
        assert env_flag("HALO_OPT_HF_GDN_FUSION") == enabled
        assert env_flag("HALO_OPT_HF_GDN_TILED") == enabled
    assert env_str("HALO_OPT_HF_CONV_QKV") is None


def test_explicit_override_checked_before_pinning(config, monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_GDN_FUSION", "off")

    def disagree(values, *args):
        assert values["tokens_per_rank"] == 1024 and not values["HALO_OPT_HF_GDN_FUSION"]
        raise ValueError("inconsistent flags")

    monkeypatch.setattr(execution, "reject_divergent_settings", disagree)
    with ExitStack() as run, pytest.raises(ValueError, match="inconsistent"):
        execution.configure_qwen35_execution(run, *config, full_text=True)
    assert env_str("HALO_OPT_HF_GDN_FUSION") == "off"
    assert env_str("HALO_OPT_HF_WIDE_GRAPH") is None


def test_dx_requires_moe(config, monkeypatch):
    monkeypatch.setenv("HALO_OPT_HF_FP8_DX", "1")
    with ExitStack() as run, pytest.raises(ValueError, match="input gradients"):
        execution.configure_qwen35_execution(run, *config, full_text=True)


def test_gate_budget_uses_tightest_rank_and_only_live_layers(monkeypatch):
    policies = [(0, 0), (1, 2), (1, 0)]
    monkeypatch.setattr(
        planner, "rank_max", lambda values: [max(a, b) for a, b in zip(values, [35, -10, -43], strict=True)]
    )
    index, caps, peak, _ = planner.resolve_ep_allocation(policies, [122, 80, 54], 100, 0, [8] * 4, prefer_gates=False)
    assert (index, caps, peak) == (1, [0, 10, 0, 0], 90)


@pytest.mark.parametrize("prefer", [True, False])
def test_gate_priority_and_infeasible_full_checkpoint(prefer):
    policies = [(0, 0), (1, 2), (1, 0)]
    for budget in range(1, 145):
        index, caps, peak, _ = planner.resolve_ep_allocation(
            policies, [135, 97, 54], budget, 0, [8] * 4, prefer_gates=prefer
        )
        assert peak == [135, 97, 54][index] + sum(caps)
        assert peak <= max(54, budget)
        if budget == 100:
            assert index == (2 if prefer else 1)
        if budget == 97 and prefer:
            assert index == 2
        if budget == 93 and prefer:
            assert index == 2 and sum(caps) == 30
        if budget < 54:
            assert index == 2 and not any(caps)
    assert planner.resolve_ep_allocation(policies, [135, 97, 54], 200, 2, [], prefer_gates=prefer)[:2] == (2, [])


def test_sparse_gate_coverage_prefers_suffix():
    policies = [(0, 0), (1, 2), (1, 0)]
    # Six of eight gates fit, so spare bytes go to the suffix first.
    index, caps, peak, _ = planner.resolve_ep_allocation(policies, [200, 96, 40], 100, 0, [8] * 8, prefer_gates=True)
    assert index == 1 and not any(caps) and peak == 96
    # Seven fit. This is enough to prefer the gate projections.
    index, caps, peak, _ = planner.resolve_ep_allocation(policies, [200, 96, 40], 110, 0, [8] * 8, prefer_gates=True)
    assert index == 2 and sum(caps) == 70 and peak == 110


def test_fp8_transpose_is_not_persistent(monkeypatch):
    weight = torch.nn.Parameter(torch.ones(2, 128, 256))
    monkeypatch.setattr(
        fp8_expert, "cast_weight_blocks_to_fp8", lambda t: (t.detach().contiguous(), torch.ones(2, 2, 1))
    )
    forward = fp8_expert._weight_operand(weight, False)
    backward = fp8_expert._weight_operand(weight, True)
    assert torch.equal(backward[0], forward[0].transpose(1, 2)) and backward[0].is_contiguous()
    witness = ref(backward[0])
    del backward
    assert witness() is None
    assert fp8_expert._weight_operand(weight, False) is forward


def test_large_fp8_forward_releases_bank(monkeypatch):
    weight = torch.nn.Parameter(torch.ones(2, 128, 256))
    monkeypatch.setenv("HALO_OPT_HF_FP8_WEIGHT_CACHE", "0")
    monkeypatch.setattr(
        fp8_expert, "cast_weight_blocks_to_fp8", lambda t: (t.detach().contiguous(), torch.ones(2, 2, 1))
    )
    left = fp8_expert._weight_operand(weight, False)
    right = fp8_expert._weight_operand(weight, False)
    assert left[0].data_ptr() != right[0].data_ptr()
    assert torch.equal(left[0], right[0])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
