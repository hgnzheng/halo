"""Select rank-uniform GPT-OSS layers whose backward can use the original activations."""

import logging

import torch
from transformers import TrainerCallback

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.runtime.consensus import agree_across_ranks, rank_min
from halo.runtime.device_caps import memory_snapshot
from halo.runtime.dtensor import to_local

logger = logging.getLogger(__name__)
_GIB = 1 << 30


def retained_layers(tokens, depth, capacity, resident, *, peak=None, previous=0, pending=0):
    """Price a full local batch even when this rank's first batch was short.

    A checkpoint frame keeps its input, received rows, layout and combined output.
    The direct path also saves four routed matrices plus attention and norm inputs.
    These are startup estimates. Keep space for transient gradients, FSDP
    all-gathers, the vocabulary head, allocator slack and changes in expert load.
    """
    cached = tokens * 40 * 1024
    incremental = tokens * 156 * 1024
    # Capacity already excludes physical headroom and external allocations.
    workspace = tokens * 256 * 1024
    spare = capacity - workspace - resident - pending - depth * cached
    limit = min(depth, max(0, spare // incremental))
    if peak is not None:
        if peak >= capacity:
            return 0
        # A direct EP8 layer saves x, gate, up and down output (four BF16
        # vectors per routed row). Price new layers for all four local experts
        # receiving six times their uniform load. The static full-batch bound
        # above still applies when the measured batch was unusually short.
        room = capacity - workspace - peak
        routed = tokens * 4 * (4 * 2880 * 2)
        marginal = incremental + 5 * routed if room > 0 else incremental
        measured = previous + room // marginal
        limit = min(limit, max(0, measured))
    return limit


def retention_order(config, depth):
    """Flash attention saves linear storage for both layer types. Prefer the longer attention span."""
    order = list(reversed(range(depth)))
    kinds = getattr(config, "layer_types", None)
    if len(kinds or ()) == depth and getattr(config, "_attn_implementation", "") in (
        "flash_attention_2",
        "flash_attention_3",
        "flash_attention_4",
    ):
        order.sort(key=lambda i: kinds[i] != "full_attention")
    return order


class GptOssMemory(TrainerCallback):
    """Decide before the first forward and recheck after Adam has allocated its moments."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.steps = 0
        self.retained = 0

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.steps = 0
        self.pressure_rollback = False
        self.order = retention_order(model.config, len(plan_layers(model)))
        if not agree_across_ranks((self.tokens, self.order)):
            raise RuntimeError("GPT-OSS activation planning requires matching token bounds and attention layouts")
        self._plan(model, initial=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        self.steps += 1
        snap = None
        flushed = False
        if self.steps == 2 and not self.pressure_rollback:
            previous = self.retained
            self._plan(model, initial=False)
            if self.retained < previous and torch.cuda.is_available():
                torch.cuda.empty_cache()
                flushed = True
        elif self.retained:
            # No local retry after an EP exchange. Evict between complete steps on every peer.
            snap = memory_snapshot()
            remaining = snap.remaining(torch.cuda.max_memory_allocated())
            if not rank_min([remaining])[0]:
                logger.warning("GPT-OSS activation reserve reached, restoring scoped checkpoints")
                self.pressure_rollback = True
                self._apply(model, 0)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                flushed = True
        if not flushed and self.tokens >= 16384 and torch.cuda.is_available():
            snap = memory_snapshot() if snap is None else snap
            if snap.fresh < (2 << 30) and snap.reserved - torch.cuda.memory_allocated() > (4 << 30):
                torch.cuda.empty_cache()

    def _plan(self, model, *, initial):
        layers = plan_layers(model)
        capacity = memory_snapshot().ceiling
        # Count local gradient storage and two lazy optimizer moments only before step one.
        pending = 3 * sum(to_local(p).nbytes for p in model.parameters() if p.requires_grad) if initial else 0
        peak = None if initial else torch.cuda.max_memory_allocated()
        local = retained_layers(
            self.tokens,
            len(layers),
            capacity,
            torch.cuda.memory_allocated(),
            peak=peak,
            previous=self.retained,
            pending=pending,
        )
        self._apply(model, rank_min([local])[0])
        logger.info(
            "GPT-OSS activation budget at %d tokens: retained %d/%d, local limit %d, available %.2f GiB, peak %s",
            self.tokens,
            self.retained,
            len(layers),
            local,
            capacity / _GIB,
            peak,
        )

    def _apply(self, model, count):
        layers = plan_layers(model)
        self.retained = count
        keep = set(self.order[:count])
        if count < len(layers) and not all(
            getattr(getattr(layer, "_gradient_checkpointing_func", None), "_ep_scoped", False) for layer in layers
        ):
            enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index not in keep


def gpt_oss_memory_callback(model, config, policy):
    opts = config.gradient_checkpointing_kwargs or {}
    if (
        getattr(model, "_halo_chunked_gpt", False)
        and model.config.hidden_size == model.config.intermediate_size == 2880
        and model.config.num_hidden_layers == 24
        and config.gradient_accumulation_steps == 1
        and config.max_length
        and config.max_length > 0
        and not config.torch_compile
        and not config.auto_find_batch_size
        and not opts.get("offload")
        and "every_n_layers" not in opts
        and policy == "off"
    ):
        return GptOssMemory(config.per_device_train_batch_size * config.max_length)
    return None
