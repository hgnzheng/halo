"""EP layer for Qwen3.5 / Qwen3.6 MoE (fused experts + sigmoid-gated shared expert)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.nn.modules import module as module_hooks
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPSharedExpertsMoELayerBase
from halo.distributed.numa_affinity import place_recompute_worker
from halo.env import env_flag
from halo.kernels.qwen35_router_graph import qwen35_router_graphs
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import QWEN3_5
from halo.models.qwen35_trunk_graph import shared_expert_graph


class EPQwen3_5MoELayer(EPSharedExpertsMoELayerBase):
    """EP layer for ``Qwen3_5MoeSparseMoeBlock``. The shared expert and its sigmoid gate are not distributed."""

    HF_MODULE_NAMES = ("Qwen3_5MoeSparseMoeBlock",)
    FAMILY = QWEN3_5

    # The native router forward still runs for the router-logits recorder.

    # ``Qwen3_5MoeTopKRouter`` renormalizes with no floor.
    _TOPK_WEIGHT_NORM_EPS = 0.0

    def _adopt_shared_experts(self, original_layer: nn.Module) -> None:
        super()._adopt_shared_experts(original_layer)
        self.shared_expert_gate = original_layer.shared_expert_gate

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """The shared softmax gating; this router has no ``norm_topk_prob`` and renormalizes unconditionally."""
        return self._softmax_gate_weights_at(router_logits, indices, normalize=True)

    def segment_router_inputs(self, hidden):
        if (
            self.fp32_router and self._can_project_biased_router(hidden)
            and getattr(self, self._shared_expert_attr, None) is not None
            and env_flag("HALO_OPT_REPLAY_BIASED_ROUTER", True)
            and torch.get_float32_matmul_precision() == "highest"
        ):
            return self.gate.weight, self._transient_balancing_bias(hidden), self.top_k
        return None

    def forward(self, hidden_states, **kwargs):
        route = kwargs.pop("decoder_route", None)
        if route is None:
            return super().forward(hidden_states, **kwargs)
        indices, weights = route
        scope = active_recompute_scope()
        if scope is not None and scope.grad_enabled:
            slot = scope.slot(self, "router_selected_ids")
            if scope.is_recompute:
                place_recompute_worker()
            else:
                slot["indices"] = indices
        # Keep load accounting, dynamic receive buffers and all collectives live.
        flat = hidden_states.flatten(0, 1)
        return self._dispatch_compute_combine(flat, indices, weights, flat.dtype).view_as(hidden_states)

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if not env_flag("HALO_OPT_REPLAY_BIASED_ROUTER", True):
            return self._route_router_choice_or_biased(flat)

        scope = active_recompute_scope()
        slot = scope.slot(self, "router_selected_ids") if scope is not None and scope.grad_enabled else None
        recompute = slot is not None and scope.is_recompute
        if recompute:
            place_recompute_worker()
        indices = slot.pop("indices", None) if recompute else None
        if (
            (recompute and indices is None)
            or kwargs.get("output_router_logits")
            or not self._can_project_biased_router(flat)
        ):
            return self._route_router_choice_or_biased(flat)

        # Qwen3.5 owns the projection weight directly, so this reads the decoder's live weight.
        if (
            slot is not None and not recompute and self.fp32_router
            and not torch.is_grad_enabled() and env_flag("HALO_OPT_QWEN35_ROUTER_GRAPH", True)
        ):
            replay = qwen35_router_graphs.run(flat, self.gate.weight, self._transient_balancing_bias(flat), self.top_k)
            if replay is not None:
                slot["indices"] = replay[0]
                return replay
        if self.fp32_router:
            with torch.autocast("cuda", enabled=False):
                logits = F.linear(flat.float(), self.gate.weight.float())
        else:
            logits = self._linear_router_logits(flat)
        if indices is None:
            # Selection saves no autograd tensors, so non-reentrant checkpointing sees the same live graph.
            indices = self._biased_topk(logits.detach())
            if slot is not None:
                slot["indices"] = indices
        return indices, self._biased_gate_weights(logits, indices)

    def _can_project_biased_router(self, flat: torch.Tensor) -> bool:
        gate = self.gate
        return (
            type(gate) is Qwen3_5MoeTopKRouter
            and "forward" not in gate.__dict__
            and not isinstance(gate.weight, DTensor)
            and not gate._forward_hooks
            and not gate._forward_pre_hooks
            and not gate._backward_hooks
            and not gate._backward_pre_hooks
            and not module_hooks._global_forward_hooks
            and not module_hooks._global_forward_pre_hooks
            and not module_hooks._global_backward_hooks
            and not module_hooks._global_backward_pre_hooks
            and self._forced_topk_indices is None
            and self._transient_balancing_bias(flat) is not None
        )

    def _biased_route(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The unbiased softmax over the selected logits: ``Qwen3_5MoeTopKRouter``'s arithmetic up to its bf16 cast."""
        indices = self._biased_topk(router_logits)
        return indices, self._biased_gate_weights(router_logits, indices)

    @staticmethod
    def _biased_gate_weights(router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return F.softmax(torch.gather(router_logits.float(), -1, indices), dim=-1)

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        output = shared_expert_graph(getattr(self, self._shared_expert_attr), self.shared_expert_gate, hidden_states)
        if output is not None:
            return output
        return super()._shared_expert_output(hidden_states) * torch.sigmoid(self.shared_expert_gate(hidden_states))

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("shared_expert_gate", self.shared_expert_gate)]
        )
