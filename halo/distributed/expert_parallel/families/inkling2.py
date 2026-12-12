"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels import inkling_mini
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.models.families.inkling2_trunk import eager_boundary
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP

    # Dispatch owns the value-dependent expert lengths and checkpoint-local
    # bookkeeping. The original EP forward still computes router scores and
    # top-k inside the compiled region immediately before this boundary.
    _dispatch_compute_combine_shared = eager_boundary(EPInkling2MoELayer._dispatch_compute_combine_shared)

    def _router_logits(self, flat):
        weight = self.gate.weight
        if not (
            inkling_mini.options.w7_router
            and getattr(self, "_inkling_wave5_fused", False)
            and self.training
            and flat.is_cuda
            and type(weight) is torch.nn.Parameter
            and not weight.requires_grad
            and weight.dtype == torch.bfloat16
        ):
            return super()._router_logits(flat)
        # Graph construction visits the same frozen projection in two phases.
        # Keep a strong reference to the source and invalidate the copy on edits.
        cache = getattr(self, "_inkling_router_float", None)
        version = (weight._version, weight.data_ptr(), weight.device, weight.shape, weight.stride())
        if cache is None or cache[0] is not weight or cache[1] != version:
            cache = self._inkling_router_float = (weight, version, weight.float())
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), cache[2])

    def _mini_sort_eligible(self, tokens, experts, weights, recv_counts):
        return (
            inkling_mini.options.w7_route_sort
            and getattr(self, "_inkling_wave5_fused", False)
            and self.training
            and self.ep_size == self.expert_tp_size == 1
            and recv_counts is None
            and tokens.is_cuda
            and tokens.dtype == torch.bfloat16
            and weights.dtype == torch.float32
            and experts.shape == weights.shape == (len(tokens), 8)
            and self.experts_per_rank == 128
            and 0 < experts.numel() < 2**31
        )

    def _sort_tokens_for_grouped_mm(self, tokens, experts, weights, *, recv_counts):
        if self._mini_sort_eligible(tokens, experts, weights, recv_counts):
            from halo.kernels.moe_permute import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                MoEGatherPermute,
            )
            from halo.kernels.moe_route_sort import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                sort_inkling_ep1,
            )

            inkling_mini.count_dispatch(self, "w7_route_sort")
            idx, w, eid, ends, inv = sort_inkling_ep1(experts, weights, self.experts_per_rank)
            return MoEGatherPermute.apply(tokens, idx, inv), ends, idx, w, eid, inv
        return super()._sort_tokens_for_grouped_mm(tokens, experts, weights, recv_counts=recv_counts)

    def _picked_gate_weights(self, gate_scores, topk_indices):
        if (
            (
                getattr(self, "_halo_capture_trunk", False)
                or (inkling_mini.options.w7_router and getattr(self, "_inkling_wave5_fused", False))
            )
            and self.training
            and self.ep_size == 1
            and gate_scores.is_cuda
            and gate_scores.dtype == torch.float32
            and self.n_group == 1
            and self.norm_topk_prob
            and self._forced_topk_indices is None
            and gate_scores.numel()
            and self.top_k <= 32
        ):
            from halo.kernels.inkling_trunk import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                NormalizePicked,
            )

            if inkling_mini.options.w7_router and getattr(self, "_inkling_wave5_fused", False):
                inkling_mini.count_dispatch(self, "w7_router")
            return NormalizePicked.apply(
                gate_scores, topk_indices, self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS
            )
        return super()._picked_gate_weights(gate_scores, topk_indices)

    def _glu_combine_packed(self, gate_up):
        if (
            inkling_mini.options.fuse_swiglu
            and getattr(self, "_inkling_wave5_fused", False)
            and fused_glu_enabled()
            and gate_up.is_cuda
            and gate_up.numel()
            and isinstance(self._fused_glu_mul, GluCombine)
            and self._fused_glu_mul.name == "softcapped_swiglu"
        ):
            from halo.kernels.inkling_triton_kernels_v5 import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                ExpertSwiGLU,
            )

            return ExpertSwiGLU.apply(gate_up, self._fused_glu_mul.gate_cap, self._fused_glu_mul.up_cap)
        return super()._glu_combine_packed(gate_up)

    def _tiled_bank(self, name):
        from halo.kernels.inkling_fast_packed_gemm import (  # noqa: PLC0415 - defer Triton kernels until dispatch
            PackedBank,
        )

        bits = getattr(self, name + "_frozen_global", None)
        return PackedBank(
            getattr(self, name + "_frozen_data"),
            getattr(self, name + "_frozen_scales"),
            None if bits is None else bits.view(torch.float32),
        )

    def build_frozen_bank(self, name):
        if not getattr(self, "_mini_tiled", False):
            return super().build_frozen_bank(name)
        # Legacy callers explicitly requesting a row-major bank get release encodings.
        from halo.kernels.lowp.frozen_bank import (  # noqa: PLC0415 - defer Triton kernels until dispatch
            FrozenExpertBank,
        )

        bank = self._tiled_bank(name)

        def rows(tiles):
            e, nt, kt, height, width = tiles.shape
            return tiles.transpose(2, 3).reshape(e, nt * height, kt * width)

        fp4 = bank.factor is not None
        data = rows(bank.codes).view(torch.uint8 if fp4 else torch.float8_e4m3fn)
        scales = rows(bank.scales).view(torch.float8_e4m3fn if fp4 else torch.uint8)
        return FrozenExpertBank(self._frozen_formats[name], data, scales, bank.factor)

    def frozen_bank_weight_count(self):
        if getattr(self, "_mini_tiled", False):
            return sum(math.prod(self._tiled_bank(name).shape) for name in self._frozen_formats)
        return super().frozen_bank_weight_count()

    def _expert_intermediate_width(self):
        if getattr(self, "_mini_tiled", False):
            return self._tiled_bank("down_proj").shape[2]
        return super()._expert_intermediate_width()

    def _compute_experts_grouped(self, tokens, experts, weights, output_dtype, *, recv_counts):
        opts = inkling_mini.options
        if (
            opts.fp8_moe_mode == "full"
            and opts.fp8_projections == "both"
            and getattr(self, "_halo_fp8_experts", None) is not None
        ):
            from halo.kernels.inkling_visits import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                checkpoint_expert_region,
            )

            grouped = super()._compute_experts_grouped

            def compute(x, ids, scores):
                if (
                    opts.w13_pre_route_quant
                    and output_dtype == torch.bfloat16
                    and self._mini_sort_eligible(x, ids, scores, recv_counts)
                ):
                    from halo.kernels.moe_permute import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                        MoEWeightedUnpermute,
                    )
                    from halo.kernels.moe_route_sort import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                        sort_inkling_ep1,
                    )

                    idx, w, row_expert, ends, inv = sort_inkling_ep1(ids, scores, self.experts_per_rank)
                    inkling_mini.count_dispatch(self, "w7_route_sort")
                    inkling_mini.count_dispatch(self, "fp8_moe")
                    inkling_mini.count_dispatch(self, "w13_pre_route_quant")
                    fuse_weight = self._halo_fp8_experts.down.scale_dx.ndim == 3 and w.is_contiguous()
                    if fuse_weight:
                        inkling_mini.count_dispatch(self, "fp8_weighted_dx")
                    with torch.amp.autocast("cuda", dtype=output_dtype):
                        out = self._halo_fp8_experts(
                            x,
                            ends,
                            token_idx=idx,
                            inv_map=inv,
                            row_expert=row_expert,
                            counts=getattr(self, "_inkling_w6_dispatches", None),
                            weights=w if fuse_weight else None,
                        )
                    return out if fuse_weight else MoEWeightedUnpermute.apply(out, w, idx, inv)
                return grouped(x, ids, scores, output_dtype, recv_counts=recv_counts)

            return checkpoint_expert_region(compute, tokens, experts, weights)
        combine = self._fused_glu_mul
        wave5 = getattr(self, "_inkling_wave5_fused", False)
        if not (
            opts.expert_epilogue
            and (not opts.loop_graph or wave5)
            and self.ep_size == self.expert_tp_size == 1
            and recv_counts is None
            and getattr(self, "_mini_tiled", False)
            and experts.shape == (len(tokens), 8)
            and tokens.is_cuda
            and tokens.numel()
            and output_dtype == torch.bfloat16
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and isinstance(combine, GluCombine)
            and combine.name == "softcapped_swiglu"
            and fused_glu_enabled()
        ):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        from halo.kernels.inkling_frozen_ffn import RoutedDown  # noqa: PLC0415 - defer Triton kernels until dispatch

        x, ends, token_idx, w, _, inv_map = self._sort_tokens_for_grouped_mm(
            tokens, experts, weights, recv_counts=recv_counts
        )
        pre = self._expert_base_proj(x, "gate_up_proj", ends, output_dtype)
        return RoutedDown.apply(
            pre,
            ends,
            self._tiled_bank("down_proj"),
            combine,
            w.to(output_dtype),
            token_idx,
            inv_map,
            wave5 and opts.fuse_swiglu,
        )

    def _grouped_expert_ffn(self, sorted_tokens, offs, sorted_expert_ids, output_dtype):
        # Training installs the banks before the first batch. Eager reference,
        # fused forward and checkpoint recomputation all take this branch.
        fp8 = getattr(self, "_halo_fp8_experts", None)
        if fp8 is not None and inkling_mini.fp8_active(
            inkling_mini.options.fp8_moe_mode, len(sorted_tokens) // self.top_k
        ):
            inkling_mini.count_dispatch(self, "fp8_moe")
            return fp8(
                sorted_tokens.to(output_dtype),
                offs,
                row_expert=sorted_expert_ids,
                counts=getattr(self, "_inkling_w6_dispatches", None),
            )
        combine = self._fused_glu_mul
        if (
            inkling_mini.options.frozen_bwd
            and getattr(self, "_mini_tiled", False)
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and sorted_tokens.is_cuda
            and sorted_tokens.numel()
            and output_dtype == torch.bfloat16
            and isinstance(combine, GluCombine)
            and combine.name == "softcapped_swiglu"
            and fused_glu_enabled()
        ):
            from halo.kernels.inkling_frozen_ffn import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                FrozenFFN,
            )

            fused = inkling_mini.options.fuse_swiglu and getattr(self, "_inkling_wave5_fused", False)
            return FrozenFFN.apply(
                sorted_tokens.to(output_dtype),
                offs,
                self._tiled_bank("gate_up_proj"),
                self._tiled_bank("down_proj"),
                combine,
                fused,
            )
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def _expert_base_proj(self, x, weight_attr, offs, out_dtype):
        if getattr(self, "_mini_tiled", False):
            from halo.kernels.inkling_fast_packed_gemm import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                grouped_mm,
            )

            inkling_mini.count_dispatch(self, "packed_persistent_mm")
            return grouped_mm(x.to(out_dtype), self._tiled_bank(weight_attr), offs)
        table = getattr(self, weight_attr + "_decode_table", None)
        if table is None:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        from halo.kernels.inkling_packed_mm import PackedMM  # noqa: PLC0415 - defer Triton kernels until dispatch

        bank = self.build_frozen_bank(weight_attr)
        return PackedMM.apply(x.to(out_dtype), offs, bank.data, bank.scales, table, bank.quant_format == "nvfp4")

    def _expert_base_proj_single(self, idx, x, weight_attr):
        if getattr(self, "_mini_tiled", False):
            from halo.kernels.inkling_fast_packed_gemm import (  # noqa: PLC0415 - defer Triton kernels until dispatch
                PackedBank,
                linear,
            )

            bank = self._tiled_bank(weight_attr)
            one = slice(idx, idx + 1)
            factor = None if bank.factor is None else bank.factor[one]
            return linear(x, PackedBank(bank.codes[one], bank.scales[one], factor))
        table = getattr(self, weight_attr + "_decode_table", None)
        if table is None:
            return super()._expert_base_proj_single(idx, x, weight_attr)
        from halo.kernels.inkling_packed_mm import decode_expert  # noqa: PLC0415 - defer Triton kernels until dispatch

        bank = self.build_frozen_bank(weight_attr)
        fp4 = bank.quant_format == "nvfp4"
        w = decode_expert(bank.data[idx], bank.scales[idx], table[idx if fp4 else 0], fp4)
        return x @ w.to(x.dtype).T

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        if inkling_mini.options.swiglu and type(self.act_fn).__name__ == "Inkling2LoopSoftcappedSwiGLU":
            self._fused_glu_mul = GluCombine.softcapped(
                self.act_fn.gate_softcap.softcap, self.act_fn.up_softcap.softcap
            )
