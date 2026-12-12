"""Select a rank-uniform suffix of GPT-OSS layers whose backward can use the original activations."""

import logging

import torch
from transformers import TrainerCallback

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.runtime.consensus import rank_min
from halo.runtime.device_caps import memory_snapshot
from halo.runtime.dtensor import to_local

logger = logging.getLogger(__name__)
_GIB = 1 << 30


def retained_layers(tokens, depth, capacity, resident, *, peak=None, previous=0, pending=0):
    """Price a full local batch even when this rank's first batch was short.

    A checkpoint frame keeps its input, received rows, layout and combined output.
    The direct path also saves four routed matrices plus attention and norm inputs.
    Both estimates include routing skew. Keep space for transient gradients, FSDP
    all-gathers, the vocabulary head, allocator slack and changes in expert load.
    """
    cached = tokens * 40 * 1024
    incremental = tokens * 156 * 1024
    # Capacity already excludes physical headroom and external allocations.
    workspace = tokens * 256 * 1024
    spare = capacity - workspace - resident - pending - depth * cached
    limit = min(depth, max(0, spare // incremental))
    if peak is not None:
        # Never increase retention on the strength of an unusually short first batch.
        measured = previous + (capacity - workspace - peak) // incremental
        limit = min(limit, max(0, measured))
    return limit


class GptOssMemory(TrainerCallback):
    """Decide before the first forward and recheck after Adam has allocated its moments."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.steps = 0
        self.retained = 0

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.steps = 0
        self._plan(model, initial=True)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        self.steps += 1
        if self.steps == 2:
            self._plan(model, initial=False)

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
        self.retained = rank_min([local])[0]
        boundary = len(layers) - self.retained
        if boundary and not all(
            getattr(getattr(layer, "_gradient_checkpointing_func", None), "_ep_scoped", False) for layer in layers
        ):
            enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
        for index, layer in enumerate(layers):
            layer.gradient_checkpointing = index < boundary
        logger.info(
            "GPT-OSS activation budget at %d tokens: retained %d/%d, local limit %d, available %.2f GiB, peak %s",
            self.tokens,
            self.retained,
            len(layers),
            local,
            capacity / _GIB,
            peak,
        )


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
