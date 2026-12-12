"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.deepep.backends import configure_gemma_latency
from halo.distributed.expert_parallel.moe_layer.backward_overlap import (
    warm_bf16_wgrad,
    warm_native,
    warm_packed_routes,
    warm_routes,
)
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag, env_str
from halo.kernels.cuda_nvrtc.startup import warm_experts
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import GEMMA4
from halo.runtime.consensus import rank_min


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4
    _gemma_output_budget = True

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def _warm_expert_gemm(self, device, dtype, hidden):
        if dtype == torch.bfloat16:
            warm_experts(device, agree=rank_min)
        if (
            self.training
            and (
                getattr(self.dispatcher, "hopper_ep", True)
                and env_flag("HALO_OPT_GEMMA4_EXPERT_FP8", env_flag("HALO_GEMMA4_FP8"))
            )
            and env_str("HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND", "deepgemm") == "deepgemm"
        ):
            warm_native(self, device)
        else:
            super()._warm_expert_gemm(device, dtype, hidden)
            if (
                device.type == "cuda"
                and dtype == torch.bfloat16
                and self.training
                and self.ep_size == 8
                and env_flag("HALO_OPT_GEMMA4_RAGGED_DW", True)
                and env_flag("HALO_OPT_EP_BWD_DW_OVERLAP", True)
            ):
                warm_bf16_wgrad(device, hidden, self._expert_intermediate_width())
            if hasattr(self, "_gemma_activation_budget") and self.experts_per_rank == 16:
                warm_packed_routes(device, hidden, self.experts_per_rank)
            elif device.type == "cuda" and self.ep_size > 1 and dtype == torch.bfloat16:
                warm_routes(device, hidden)

    def _use_backward_overlap(self, flat, weights) -> bool:
        scope = active_recompute_scope()
        fp8 = getattr(self.dispatcher, "hopper_ep", True) and env_flag(
            "HALO_OPT_GEMMA4_EXPERT_FP8", env_flag("HALO_GEMMA4_FP8")
        )
        native = fp8 and env_str("HALO_OPT_GEMMA4_EXPERT_FP8_BACKEND", "deepgemm") == "deepgemm"
        # Both passes must use the same fused block. The scoped dispatch and combine replay their handles.
        checkpoint = scope is not None and scope.grad_enabled and (native or not fp8)
        eligible = (
            env_flag("HALO_OPT_EP_BWD_DW_OVERLAP", True)
            and self.training
            and (torch.is_grad_enabled() or checkpoint)
            and flat.is_cuda
            and self.ep_size > 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and (scope is None or checkpoint)
            and hasattr(self.dispatcher.backend, "dispatch_backward_async")
            and self._can_use_fused_packed_moe_tail(flat)
            and flat.dtype == torch.bfloat16
            and self.gate_up_proj.dtype == self.down_proj.dtype
            and (self.down_proj.dtype == flat.dtype or (native and self.down_proj.dtype == torch.float32))
            and self.gate_up_proj.requires_grad
            and self.down_proj.requires_grad
            and (weights.requires_grad or checkpoint)
        )
        if self.training and torch.is_grad_enabled() and fp8 and not eligible:
            raise RuntimeError("Gemma expert FP8 training requires the legacy DeepEP packed expert block")
        return eligible

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        if getattr(self.dispatcher, "hopper_ep", True) and env_flag("HALO_OPT_GEMMA4_LL_FP8"):
            if (
                (
                    getattr(self.dispatcher, "hopper_ep", True)
                    and env_flag("HALO_OPT_GEMMA4_EXPERT_FP8", env_flag("HALO_GEMMA4_FP8"))
                )
                or env_flag("HALO_OPT_GEMMA4_GRAPH", True)
                or hidden_states.dtype != torch.bfloat16
                or self.expert_tp_size != 1
                or (
                    self.training
                    and torch.is_grad_enabled()
                    and not self._use_backward_overlap(hidden_states, top_k_weights)
                )
            ):
                raise ValueError("Low-latency dispatch requires packed BF16 experts without graph capture or ETP")
            configure_gemma_latency(self.dispatcher)
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
