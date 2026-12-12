"""Prepare frozen FP8 experts after the SFT trainer finishes model placement and resume."""

import logging
from contextlib import ExitStack, contextmanager

import torch
from transformers import TrainerCallback

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels import inkling_grouped_dx, inkling_mini
from halo.kernels.halo_fp8_frozen_moe import install_frozen_experts, require_frozen_expert_layer
from halo.kernels.inkling_memory import capture_capacity


@contextmanager
def fp8_training(trainer):
    """Install after Trainer's last model move and remove before final export."""
    with ExitStack() as cleanup:

        class Prepare(TrainerCallback):
            def on_train_begin(self, args, state, control, model, **kwargs):
                if args.world_size != 1:
                    raise ValueError("FP8 MoE training requires one process")
                # PEFT wraps the text model. Resolve by its physical decoder stack
                # so a repeated loop visit keeps its original layer precision.
                stacks = [
                    m.layers
                    for m in model.modules()
                    if isinstance(getattr(m, "layers", None), (list, tuple, torch.nn.ModuleList))
                    and len(m.layers) == 24
                    and all(isinstance(getattr(layer, "mlp", None), EPInkling2LoopMoELayer) for layer in m.layers)
                ]
                stacks = {id(stack): stack for stack in stacks}
                if len(stacks) != 1:
                    raise ValueError("FP8 MoE requires one 24-layer Inkling-2-Mini decoder stack")
                stack = next(iter(stacks.values()))
                opts = inkling_mini.options
                layers = [
                    layer.mlp
                    for i, layer in enumerate(stack)
                    if inkling_mini.use_fp8_layer(opts.fp8_moe_mode, i, len(stack))
                ]
                for layer in layers:
                    require_frozen_expert_layer(layer)
                device = layers[0].down_proj.device
                before = torch.cuda.memory_allocated(device)
                original_bytes = sum(p.nbytes for layer in layers for _, p in layer.expert_named_params())
                tokens = (getattr(args, "max_length", None) or 0) * args.per_device_train_batch_size
                free, total = torch.cuda.mem_get_info(device)
                available = (
                    capture_capacity(free, torch.cuda.memory_reserved(device), opts.allocator_limit, total) - before
                )
                block_dx = inkling_grouped_dx.choose_block_cache(
                    opts, [p for layer in layers for _, p in layer.expert_named_params()], available, tokens
                )
                scratches = {}
                for layer in layers:
                    install_frozen_experts(
                        layer, cleanup, opts.fp8_moe_mode, opts.fp8_projections, scratches, block_dx=block_dx
                    )

                def release_graphs():
                    for module in model.modules():
                        release = getattr(module, "_inkling_release_fp8_graph", None)
                        if release is not None and "_inkling_release_fp8_graph" in vars(module):
                            release()

                # Join the final scratch reads before ExitStack releases the banks
                # and restores the original BF16 masters on the installation stream.
                for scratch in scratches.values():
                    cleanup.callback(scratch.released.synchronize)
                cleanup.callback(release_graphs)
                if opts.fp8_projections == "both":
                    packed_bytes = dx_bytes = 0
                    for layer in layers:
                        experts = layer._halo_fp8_experts
                        for bank in (experts.gate, experts.down):
                            if block_dx:
                                if bank.weight_dx.shape != bank.weight.shape or not bank.weight_dx.is_contiguous():
                                    raise RuntimeError("Expected an input-major DeepGEMM expert bank")
                                dx_bytes += bank.weight_dx.nbytes + bank.scale_dx.nbytes
                            elif (
                                bank.weight.data_ptr() != bank.weight_dx.data_ptr() or bank.scale is not bank.scale_dx
                            ):
                                raise RuntimeError("Expected one shared FP8 weight and scale per projection")
                            packed_bytes += bank.weight.nbytes + bank.scale.nbytes
                        if any(p.device.type != "cpu" for _, p in layer.expert_named_params()):
                            raise RuntimeError("BF16 expert parameter still on GPU")
                    if block_dx:
                        logging.getLogger(__name__).info(
                            "Mini DeepGEMM dX cached %d physical banks (%d bytes)", 2 * len(layers), dx_bytes
                        )
                        packed_bytes += dx_bytes
                    if not block_dx and len(scratches) != 2:
                        raise RuntimeError("Expected exactly one transpose workspace per projection")
                    scratch_bytes = sum(s.codes.nbytes + s.ones.nbytes for s in scratches.values())
                    after = torch.cuda.memory_allocated(device)
                    logging.getLogger(__name__).info(
                        "Mini experts CPU BF16 bytes=%d GPU FP8 bytes=%d scratch bytes=%d allocated before=%d after=%d",
                        original_bytes,
                        packed_bytes,
                        scratch_bytes,
                        before,
                        after,
                    )
                    # The allocator rounds storage sizes. A large discrepancy signals a live alias.
                    if after > before - original_bytes + packed_bytes + scratch_bytes + 0.01 * original_bytes:
                        raise RuntimeError("FP8 install did not release the expected GPU allocation")
                logging.getLogger(__name__).info(
                    "Initialized native SM90 FP8 MoE mode=%s projections=%s on %d physical layers",
                    opts.fp8_moe_mode,
                    opts.fp8_projections,
                    len(layers),
                )

        cb = Prepare()
        trainer.add_callback(cb)
        cleanup.callback(trainer.remove_callback, cb)
        yield
