"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.backends import build_ep_backend, deep_ep
from halo.distributed.expert_parallel.deepep.collective_ep import CollectiveEP
from halo.distributed.expert_parallel.families.nemotron_backward import NemotronReplay
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag, nemotron_fp8_dispatch_enabled, nemotron_fp8_enabled
from halo.kernels.ep8_fp8 import warm_dispatch, weight_cache_limit
from halo.kernels.moe_route_sort import aligned_plan
from halo.kernels.nemotron_experts import receive_plan, warm_expert_backward
from halo.kernels.nemotron_graph import active_block
from halo.kernels.nemotron_latency import low_latency_experts
from halo.kernels.nemotron_router import LightningRoute
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import NEMOTRON_H
from halo.models.nemotron_sac import mode
from halo.runtime.device_caps import BF16_TARGETS, capability

logger = logging.getLogger(__name__)


@cache
def _shared_stream(device):
    return torch.cuda.Stream(device=device)


def _shared_ffn(x, up, down):
    return F.linear(torch.square(F.relu(F.linear(x, up))), down)


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H
    PREFER_LOCAL_EP = True
    _single_stream = False
    _overlap_tokens = 0

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _plain_shared_expert(self):
        shared = getattr(self, self._shared_expert_attr, None)
        return (
            type(shared).__name__ == "NemotronHMLP"
            and type(shared.act_fn).__name__ == "ReLUSquaredActivation"
            and type(shared.up_proj) is type(shared.down_proj) is nn.Linear
            and shared.up_proj.bias is shared.down_proj.bias is None
            and not any(m._forward_hooks or m._forward_pre_hooks for m in shared.modules())
        )

    def _shared_expert_output(self, hidden_states):
        graph = active_block.get()
        if graph is not None and self._plain_shared_expert():
            shared = getattr(self, self._shared_expert_attr)
            result = graph.run(_shared_ffn, (hidden_states, shared.up_proj.weight, shared.down_proj.weight))
            if result is not None:
                return result
        return super()._shared_expert_output(hidden_states)

    def _dispatch_compute_combine_shared(self, flat, experts, weights, input_dtype, orig_shape, shared_fn):
        if not (
            self._overlap_tokens
            and shared_fn is not None
            and len(flat) <= self._overlap_tokens
            and mode.get()
            and active_block.get() is None
            and self._uses_expert_replay(flat, input_dtype)
            and type(self.fc1_latent_proj) is type(self.fc2_latent_proj) is nn.Identity
            and self._plain_shared_expert()
            and not torch.cuda.is_current_stream_capturing()
        ):
            return super()._dispatch_compute_combine_shared(flat, experts, weights, input_dtype, orig_shape, shared_fn)

        current = torch.cuda.current_stream(flat.device)
        side = _shared_stream(flat.device)
        side.wait_stream(current)
        flat.record_stream(side)
        try:
            # Reentrant forward can start the shared branch before the dispatch count readback.
            shared = None
            if not torch.is_grad_enabled():
                with torch.cuda.stream(side):
                    shared = shared_fn()
            flat, weights, packet = self._prepare_dispatch(self.fc1_latent_proj(flat), experts, weights, input_dtype)
            local = self._received_compute_combine(flat, weights, *packet, input_dtype, local_only=True)
            # Build the shared graph between local experts and combine. Backward can then queue the
            # reverse exchange first and run shared gradients on their forward stream before local dX.
            if shared is None:
                with torch.cuda.stream(side):
                    shared = shared_fn()
            with self._perf("ep.combine"):
                _, _, gates, handle, _ = packet
                routed = self.dispatcher.combine(local, gates, handle, owner=self)
        finally:
            current.wait_stream(side)
        shared.record_stream(current)
        return self.fc2_latent_proj(routed).view(*orig_shape) + shared

    def _route_hidden_states(self, flat: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self._router_logits(flat).float()
        if (
            logits.is_cuda
            and self.training
            and flat.dtype == torch.bfloat16
            and flat.size(1) == 2688
            and self.ep_size == 8
            and self.expert_tp_size == 1
            and self.num_experts == 128
            and self.top_k == 6
            and self.n_group == self.topk_group == 1
            and self.norm_topk_prob
            and self.routed_scaling_factor == 2.5
            and self._TOPK_WEIGHT_NORM_EPS == 1e-20
            and self._forced_topk_indices is None
            and self._transient_balancing_bias(logits) is None
            and logits.shape == (flat.size(0), 128)
            and flat.size(0) > 0
            and logits.is_contiguous()
            and capability(logits.device) in BF16_TARGETS
            and env_flag("HALO_NEMOTRON_FUSED_ROUTER", True)
        ):
            target = self._native_balancing_target()
            if target is not None:
                bias = getattr(*target)
                if (
                    bias.shape == (128,)
                    and bias.dtype == torch.float32
                    and bias.device == logits.device
                    and bias.is_contiguous()
                ):
                    ids, scores = LightningRoute.apply(logits, bias)
                    # Leave the six-term sum and its broadcast adjoint in the native reduction order.
                    return ids, self._renormalize_topk_weights(scores) * self.routed_scaling_factor
        return self.route_tokens_to_experts(logits)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), self.gate.weight.float())

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        if mode.get() == 4 and getattr(self, "_latency_tokens", 0):
            if (
                flat.size(1) != 2688
                or self.num_experts != 128
                or self.top_k != 6
                or type(self.fc1_latent_proj) is not nn.Identity
                or type(self.fc2_latent_proj) is not nn.Identity
                or self.ep_size != 8
                or self.expert_tp_size != 1
                or self._expert_lora_attrs
                or not self._use_grouped_mm
                or (self._lowp and self._lowp.enabled)
                or flat.dtype != torch.bfloat16
                or self.up_proj.dtype != flat.dtype
                or self.down_proj.dtype != flat.dtype
                or type(self.act_fn).__name__ != "ReLUSquaredActivation"
            ):
                raise ValueError("Low-latency dispatch needs full BF16 Lightning EP8 with grouped projections")
            self._record_routing(experts)
            buffer = self.dispatcher.backend.low_latency_buffer()
            rank = torch.distributed.get_rank(self.dispatcher.dispatch_group)
            return low_latency_experts(
                flat,
                experts.to(deep_ep().topk_idx_t).contiguous(),
                weights.contiguous(),
                self.up_proj,
                self.down_proj,
                buffer,
                rank,
                self._latency_tokens,
            )
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def configure_expert_schedule(self, single_stream):
        """Choose the stream and transport policy before any DeepEP handle can be live."""
        if not single_stream:
            return
        dispatcher = self.dispatcher
        if dispatcher.backend.buffer is not None:
            raise RuntimeError("Configure Nemotron expert streams before the first dispatch")
        if dispatcher.ep_config.ep_buffer_backend == "auto" and not isinstance(dispatcher.backend, CollectiveEP):
            # Undo the latency-oriented local legacy override. Explicit transports stay pinned.
            dispatcher.backend = build_ep_backend(dispatcher, "auto")
        self._local_ep = False
        self._single_stream = True

    def _uses_expert_replay(self, flat, input_dtype):
        scope = active_recompute_scope()
        return (
            self.training
            and self.ep_size == 8
            and self.num_experts == 128
            and self.top_k == 6
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and flat.is_cuda
            and not self.dispatcher._noop
            and flat.shape[1] == 2688
            and self.up_proj.shape == (16, 2688, 1856)
            and self.down_proj.shape == (16, 1856, 2688)
            and self.up_proj.dtype == self.down_proj.dtype == flat.dtype == input_dtype == torch.bfloat16
            and self.up_proj.requires_grad
            and self.down_proj.requires_grad
            and not self._expert_lora_attrs
            and not (self._lowp and self._lowp.enabled)
            and type(self.act_fn).__name__ == "ReLUSquaredActivation"
            and ((scope is not None and scope.grad_enabled) or (scope is None and mode.get() == 4))
            and env_flag("HALO_NEMOTRON_EP_DW_OVERLAP", True)
            and capability(flat.device) in BF16_TARGETS
        )

    def _fp8_projections(self):
        return nemotron_fp8_enabled() and getattr(self, "_fp8_admitted", False)

    def _dispatch_tokens(self, flat, experts, weights, input_dtype):
        if not self._uses_expert_replay(flat, input_dtype):
            return super()._dispatch_tokens(flat, experts, weights, input_dtype)
        # The wire choice must agree even when token counts and memory headroom differ.
        wire = getattr(self, "_fp8_admitted", False) and nemotron_fp8_dispatch_enabled()
        backend = self.dispatcher.backend
        width = getattr(backend, "_padded_hidden", flat.shape[1])
        if getattr(self, "_warmed_wire", None) != wire:
            warm_expert_backward(flat.device, flat.size(1), self.down_proj.size(1), width, wire)
            if wire:
                warm_dispatch(self.up_proj, self.down_proj, self.top_k, self._lowp_weight_cacheable, width)
                logger.info(
                    "Lightning EP8 dispatch uses lossy E4M3 with FP32 scales. "
                    "Up-projection dW reads the same packet. Packed weight cache limit %d MiB.",
                    weight_cache_limit() >> 20,
                )
            self._warmed_wire = wire
        if wire:
            return self.dispatcher.dispatch_fp8(flat, experts, weights, self)
        # The replay function owns the dispatch adjoint through flat and weights.
        with torch.no_grad():
            return super()._dispatch_tokens(flat, experts, weights, input_dtype)

    def _received_compute_combine(
        self,
        flat,
        weights,
        recv_x,
        recv_topk_idx,
        recv_topk_weights,
        handle,
        recv_counts,
        input_dtype,
        *,
        local_only=False,
    ):
        if not self._uses_expert_replay(flat, input_dtype):
            return super()._received_compute_combine(
                flat, weights, recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts, input_dtype
            )
        scope = active_recompute_scope()
        slot = scope.slot(self, "experts") if scope is not None else {}
        wire = isinstance(recv_x, tuple)
        local_fp8 = self._fp8_projections()
        if wire and not (local_fp8 and nemotron_fp8_dispatch_enabled()):
            raise RuntimeError("Unexpected FP8 packet on a BF16 dispatch")
        if "plan" not in slot:
            slot["single_stream"] = self._single_stream
            slot["local_only"] = local_only
            plan = None
            if recv_topk_weights.size(0):
                counts = self._require_recv_counts(recv_counts)
                if wire:
                    plan = aligned_plan(recv_topk_idx, counts)
                else:
                    plan, ordered = receive_plan(recv_x, recv_topk_idx, self.experts_per_rank, counts)
                    if ordered is not None:
                        slot["ordered"] = ordered
                        del ordered
            slot["plan"] = plan
            if scope is not None and plan is not None:
                # Charge the padded stride of the retained up projection against the checkpoint budget.
                width = self.down_proj.size(1)
                stride = (width + 127) // 128 * 128 if wire else width
                if len(plan.token_indices) * stride <= 2 * len(flat) * self.top_k * width:
                    slot["retain"] = mode.get()
                # Check grad mode here. Function.forward also runs under no_grad during replay.
                if (
                    scope.grad_enabled
                    and not scope.is_recompute
                    and not torch.is_grad_enabled()
                    and not wire
                    and not local_fp8
                    and recv_x.dtype == torch.bfloat16
                    and plan.token_indices.numel()
                    and slot.get("retain", 0) < 2
                ):
                    slot["release_ordered"] = True
        if slot["local_only"] != local_only:
            raise RuntimeError("Nemotron checkpoint replay changed the combine schedule")
        # A replayed combine only needs the local output shape for its gradient. Alias the receive
        # instead of retaining a second local output per checkpoint or repeating the gather.
        cached = recv_x if local_only and scope is not None and scope.is_recompute else slot.get("combined")
        combined = NemotronReplay.apply(
            flat,
            weights,
            self.up_proj,
            self.down_proj,
            (
                recv_x,
                recv_topk_weights,
                slot["plan"],
                cached,
                local_fp8,
                self._lowp_weight_cacheable,
                slot,
            ),
            self.dispatcher.backend,
            handle,
        )
        if not local_only and scope is not None and not scope.is_recompute:
            slot["combined"] = combined.detach()
        return combined

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
