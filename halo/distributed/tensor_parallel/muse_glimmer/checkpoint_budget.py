"""Budget extra saved activations after two optimizer steps at the run's batch and sequence limits."""

import logging
from dataclasses import dataclass

import torch
import torch.distributed as dist

from halo.distributed.tensor_parallel.muse_glimmer.loss import SCORE_TILE
from halo.distributed.tensor_parallel.muse_glimmer.projections import FP8_RESERVE
from halo.distributed.tensor_parallel.muse_glimmer.residency import Allocation, Prices, set_residency
from halo.distributed.tensor_parallel.muse_glimmer.sequence_parallel import (
    SEQUENCE_ROWS,
    checkpoint_input_rows,
    supports_replay_workload,
)
from halo.distributed.tensor_parallel.muse_glimmer.vocabulary import head_workspace, streaming_head
from halo.hardware import DeviceCapabilities
from halo.runtime.adaptive_plan import compute_rank_min_budget

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReplayBudget:
    budget: int
    pool: int
    price: int
    segment: int
    prices: Prices | None = None

    def allocation(self, layers):
        available = max(0, self.budget - self.pool)
        if self.prices is not None:
            return self.prices.allocate(available, self.price, self.segment)
        affordable = min(layers, available // self.price)
        return Allocation(affordable - affordable % self.segment)

    def count(self, layers):
        return self.allocation(layers).layers


def peak_limit(device):
    """COLLECTIVE. Cap the physical budget by the local allocator fraction."""
    caps = DeviceCapabilities.probe(device)
    stats = torch.cuda.memory_stats(device)
    inactive = stats["inactive_split_bytes.all.current"]
    reusable = max(0, stats["reserved_bytes.all.current"] - inactive)
    fraction = torch.cuda.memory.get_per_process_memory_fraction(device)
    physical = compute_rank_min_budget(caps.free_bytes + reusable, caps.total_bytes)
    return max(0, min(int(caps.total_bytes * fraction) - inactive, physical))


def activation_bytes(config, batch, length, compact=False):
    """Allowance per unchecked decoder. Include the four sandwich norms, attention gate and three MLP planes.
    Allow FP32 intermediates for the two weightless Q/K norms. Quadratic eager/SDPA paths get a dense score allowance.
    """
    h, i = config.hidden_size, config.intermediate_size // 2
    q, k = (heads // 2 * config.head_dim for heads in (config.num_attention_heads, config.num_key_value_heads))
    if compact and config._attn_implementation == "flash_attention_2":
        # The checkpoint already keeps its input. Additional planes: two normalized inputs,
        # two output projections, the mid-block residual, two MLP columns, Q/K before
        # and after normalization, V, attention output, sigmoid gate and gated output.
        planes = 5 * h + 2 * i + 5 * q + 3 * k
        stats = 4 + config.num_attention_heads + config.num_key_value_heads // 2
        return batch * length * (2 * planes + 4 * stats), 0
    per_token = 2 * (10 * h + 4 * i + 8 * q + 6 * k) + 4 * (2 * q + 2 * k)
    if getattr(config, "_attn_implementation", None) not in (
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
    ):
        per_token += 8 * config.num_attention_heads * length
    return batch * length * per_token, 0


def shape_budget(
    config, batch, length, observed, count, replay, *, compact=False, graph=False, supervised=0, segment=1
):
    """Price a full-length step even when the collator padded the probe step to a shorter local maximum."""
    cost, workspace = activation_bytes(config, batch, length, compact)
    if observed is None:
        return cost, workspace
    b, s, element_size = observed
    seen, _ = activation_bytes(config, b, s, compact)
    # Every checkpoint already retains its residual input. One replay also needs a full block of working memory.
    tokens = max(0, batch * length - b * s)
    workspace += count * tokens * config.hidden_size * element_size + max(0, cost - seen)
    scaled_replay = (replay * cost + seen - 1) // max(1, seen)
    # The observed peak already includes both BF16 derivative buffers.
    # Allow all remaining tokens to be supervised on a later step.
    more = batch * length - min(max(0, supervised), b * s, batch * length)
    if streaming_head(batch * length):
        workspace += head_workspace(batch * length, config.hidden_size, config.vocab_size)
    else:
        workspace += 4 * more * (config.vocab_size // 2)
        # A newly populated score tile also needs FP32 log probabilities.
        workspace += 8 * min(batch * length, SCORE_TILE) * (config.vocab_size // 2)
    if graph:
        # Two private gradient sets, one shared weight slab and both graph pools.
        h = config.hidden_size
        qk = (3 * config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim
        weight_bytes = h * (qk + 3 * config.intermediate_size + 8)
        workspace += segment * (3 * weight_bytes + 4 * max(cost, scaled_replay))
        # Graphs retain full inputs even where eager checkpoints save TP shards.
        rows = batch * length
        workspace += count * (rows - checkpoint_input_rows(rows)) * h * element_size
    if compact and config._attn_implementation == "flash_attention_2":
        # The probe includes the outgoing residual, already retained by the following checkpoint.
        extra = scaled_replay - batch * length * config.hidden_size * element_size
        return (max(cost, extra) * 21 + 19) // 20, workspace
    return max(cost, (5 * scaled_replay + 3) // 4), workspace


def attention_budget(config, batch, length, observed, count, replay):
    """Price attention only. Each feed-forward checkpoint replaces a whole-layer checkpoint."""
    b, s, element = observed
    tokens, seen = batch * length, b * s
    h = config.hidden_size
    q, k = (heads * config.head_dim // 2 for heads in (config.num_attention_heads, config.num_key_value_heads))
    # Input, normalized input, row output, Q/K before and after normalization, V,
    # attention, sigmoid and gated output. Include packed copies for masked rows.
    planes = 3 * h + 5 * q + 3 * k + 2 * (q + k)
    stats = 2 + config.num_attention_heads + config.num_key_value_heads // 2
    estimated = tokens * (planes * element + stats * 4)
    scaled = (replay * tokens + seen - 1) // seen
    # At least the two MLP columns are absent when only attention is kept.
    price = max(estimated, scaled - tokens * element * config.intermediate_size)
    price = (price * 11 + 9) // 10
    # Just below the split threshold a shorter batch may actually save more rows.
    rows = max(min(tokens, SEQUENCE_ROWS), checkpoint_input_rows(tokens))
    residual = count * max(0, rows - checkpoint_input_rows(seen)) * h * element
    growth = max(0, scaled - replay)
    # Reserve a complete gather and a scatter shard, plus a fully supervised head.
    scratch = 3 * checkpoint_input_rows(tokens) * h * element
    extra = residual + growth + scratch + head_workspace(tokens, h, config.vocab_size)
    return price, extra


def apply_retention(layers, count, *, selective=False, capture=False, upgraded=0):
    """Save the last layers first. For attention alone, prioritize full attention over sliding windows."""
    order = sorted(layers, key=lambda layer: layer.self_attn.sliding_window is None) if selective else layers
    retained = order[len(order) - count :]
    for layer in layers:
        layer._muse_capture = capture
        layer.gradient_checkpointing = True
        layer._muse_keep_attention = False
    for i, layer in enumerate(retained):
        attention_only = selective and i < count - upgraded
        layer.gradient_checkpointing = attention_only
        layer._muse_keep_attention = attention_only
    return list(retained)


def adapt(model, args, reading, observed, prices=(None, None)):
    """COLLECTIVE. Apply full-budget eager retention first and reserve no graph memory until its trial."""
    layers = model.model.language_model.layers
    enabled = [layer for layer in layers if layer.gradient_checkpointing]
    device = next(model.parameters()).device
    batch, length = args.per_device_train_batch_size, args.max_length
    measured = (
        observed is not None
        and 0 < observed[0] <= batch
        and 0 < observed[1] <= length
        and observed[2] == 2
        and reading is not None
        and reading.layer_recompute_bytes > 0
    )
    selective = getattr(model, "_muse_selective", False)
    segment = 2 if all(hasattr(layer, "_muse_segment") for layer in layers) else 1
    can_capture = (
        measured
        and model._muse_graph_length == length
        and supports_replay_workload(batch, length)
        and observed == (batch, length, 2)
        and len(enabled) == len(layers)
    )
    cfg = model.config.text_config
    price = graph_price = 1
    workspace = pool = full_price = 0
    if measured:
        inputs = cfg, batch, length, observed, len(layers), reading.layer_recompute_bytes
        kwargs = {
            "compact": getattr(model, "_muse_decoder", False),
            "supervised": getattr(model, "_muse_supervised", 0),
            "segment": segment,
        }
        if selective:
            price, workspace = attention_budget(*inputs)
            if prices[0] and prices[0].feedforward_us and observed == (batch, length, 2):
                # Restoring the whole layer also replaces a sharded checkpoint input.
                # Charge at least the two additional BF16 feed-forward columns.
                tokens = batch * length
                full, _ = shape_budget(*inputs, **kwargs)
                residual = (tokens - checkpoint_input_rows(tokens)) * cfg.hidden_size * observed[2]
                full_price = max(full, price + tokens * cfg.intermediate_size * observed[2]) + residual
        else:
            price, workspace = shape_budget(*inputs, **kwargs)
            if getattr(model, "_muse_fp8", False):
                workspace += FP8_RESERVE
        if can_capture:
            graph_price, graph_workspace = shape_budget(*inputs, **kwargs, graph=True)
            pool = max(0, graph_workspace - workspace)

    available = peak_limit(device) - torch.cuda.max_memory_allocated(device) - workspace
    if not measured or (selective and len(enabled) != len(layers)):
        available = 0
    # Negate costs for a single vote on the smallest headroom and the largest prices.
    vote = torch.tensor(
        [
            len(enabled), -len(enabled), -price, -graph_price, -pool, max(0, available),
            -full_price, int(bool(full_price)), int(can_capture),
        ],
        dtype=torch.int64,
        device=device,
    )
    dist.all_reduce(vote, op=dist.ReduceOp.MIN)
    count, negative_largest, neg_price, neg_graph_price, neg_pool, budget, neg_full, upgrade, allowed = vote.tolist()
    if count != -negative_largest:
        raise RuntimeError("Inconsistent Muse checkpoint count across ranks")
    price = -neg_price
    eager, graph = prices if count == len(layers) else (None, None)
    if upgrade and eager:
        choice = eager.allocate(budget, price, 1, full_price=-neg_full)
    else:
        choice = ReplayBudget(budget, 0, price, 1, eager).allocation(count)
    keep = choice.layers
    model._muse_eager = choice
    set_residency(model, choice.units)
    if eager:
        mib = 1 << 20
        logger.info(
            "Muse eager saved estimate %.2f us, weights %d bytes, gather us/MiB %s, recompute us/MiB %s",
            choice.saved_us,
            choice.weight_bytes,
            [round(t * mib / size, 3) for size, t in eager.weights],
            [round(t * mib / price, 3) for t in eager.recompute_us],
        )
    trial = ReplayBudget(budget, -neg_pool, -neg_graph_price, segment, graph)
    model._muse_trial = trial if allowed and trial.count(count) else None
    retained = apply_retention(enabled, keep, selective=selective, upgraded=choice.upgraded)
    logger.info(
        "Muse eager retention %d/%d, attention only=%d, budget=%d, graph pool estimate=%d bytes",
        keep,
        count,
        keep - choice.upgraded if selective else 0,
        budget,
        trial.pool,
    )
    return retained, price
