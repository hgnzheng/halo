"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.backends import build_ep_backend
from halo.distributed.expert_parallel.deepep.collective_ep import CollectiveEP
from halo.distributed.expert_parallel.families.gpt_oss_experts import GptOssExperts, warm_gpt_oss_experts
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag
from halo.kernels.cuda_nvrtc.startup import warm_experts
from halo.kernels.fused_glu import ExpertBiasedGLU, GluCombine, fused_glu_enabled
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS
from halo.runtime.consensus import rank_min
from halo.runtime.device_caps import BF16_TARGETS, capability

logger = logging.getLogger(__name__)


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

        legacy_fp8 = env_flag("HALO_GPT_OSS_FP8")
        self._fp8_moe = env_flag("HALO_OPT_GPTOSS_FP8_MOE", legacy_fp8)
        self._fp8_dispatch = env_flag("HALO_OPT_GPTOSS_FP8_DISPATCH", legacy_fp8)
        grouped_layout = (
            self.ep_size == 8
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and not self.fp32_experts
            and self.num_experts == 32
            and self.top_k == 4
            and self.hidden_dim == 2880
        )
        self._fused_gate_up = grouped_layout and not self._fp8_moe
        self._overlap_experts = (
            grouped_layout
            and not self.dispatcher.spans_domains
            and fused_glu_enabled()
            and torch.cuda.is_available()
            and capability() in BF16_TARGETS
        )
        if (self._fp8_moe or self._fp8_dispatch) and (
            not self._overlap_experts or capability() != (9, 0) or isinstance(self.dispatcher.backend, CollectiveEP)
        ):
            raise ValueError("GPT-OSS FP8 requires single-node Hopper EP8 grouped BF16 experts")
        if self._fp8_dispatch:
            self.dispatcher.backend = build_ep_backend(self.dispatcher, "legacy")
            self.dispatcher.backend.fp8_dispatch = True

    def _warm_expert_gemm(self, device, dtype, hidden):
        if dtype == torch.bfloat16:
            warm_experts(device, rank_min)
        super()._warm_expert_gemm(device, dtype, hidden)
        if not self._overlap_experts:
            return
        banks = ("gate_up_proj", "down_proj") if hasattr(self, "gate_up_proj") else ("gate_proj_gmm", "up_proj_gmm", "down_proj")
        params = [getattr(self, name + suffix, None) for name in banks for suffix in ("", "_bias")]
        if (
            dtype != torch.bfloat16
            or self._expert_lora_attrs
            or self._lowp is not None
            or any(t is None or t.dtype != dtype or not t.is_contiguous() for t in params)
        ):
            if self._fp8_moe or self._fp8_dispatch:
                raise ValueError("GPT-OSS FP8 requires unadapted contiguous BF16 expert banks and biases")
            self._overlap_experts = False
            return
        warm_gpt_oss_experts(self, device, hidden)
        if self._fp8_moe or self._fp8_dispatch:
            logger.warning("GPT-OSS FP8 moe=%s dispatch=%s", self._fp8_moe, self._fp8_dispatch)

    def _dispatch_compute_combine(self, flat, experts, weights, input_dtype):
        if self._overlap_experts:
            self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
        if not self._overlap_experts:
            return super()._dispatch_compute_combine(flat, experts, weights, input_dtype)
        if input_dtype != torch.bfloat16:
            raise ValueError("GPT-OSS expert input dtype changed after BF16 warmup")
        self._record_expert_load(experts)
        if self._capture_routing:
            self._captured_routing_chunks.append(experts.detach().to(torch.int16))
        if hasattr(self, "gate_up_proj"):
            gate, up = self.gate_up_proj, None
            bg, bu = self.gate_up_proj_bias, None
        else:
            gate, up = self.gate_proj_gmm, self.up_proj_gmm
            bg, bu = self.gate_proj_gmm_bias, self.up_proj_gmm_bias
        return GptOssExperts.apply(
            self._rank_uniform_dispatch_input(flat, weights),
            experts,
            weights,
            gate,
            up,
            self.down_proj,
            bg,
            bu,
            self.down_proj_bias,
            self,
        )

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. The fused path keeps this layout.
        Other grouped and tensor-parallel paths split it at load time. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        if self._use_grouped_mm and not self._fused_gate_up:
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu.interleaved(self._proj_with_bias(idx, x, "gate_up_proj"))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Grouped GEMM expert FFN: fused interleaved ``gate_up_proj`` on EP8 BF16, else de-interleaved pair."""
        if hasattr(self, "gate_up_proj"):
            gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            gate_up_bias = getattr(self, "gate_up_proj_bias", None)
            if (
                self.ep_size == 8
                and gate_up.is_cuda
                and gate_up.numel()
                and fused_glu_enabled()
                and gate_up_bias is not None
                and gate_up.dtype == gate_up_bias.dtype == torch.bfloat16
                and all(t.is_contiguous() for t in (gate_up, gate_up_bias, sorted_expert_ids))
            ):
                gated = ExpertBiasedGLU.apply(gate_up, None, gate_up_bias, None, sorted_expert_ids, self._gptoss_glu)
            else:
                if gate_up_bias is not None:
                    gate_up = gate_up + MoEExpertBiasGather.apply(gate_up_bias, sorted_expert_ids)
                gated = self._gptoss_glu.interleaved(gate_up)
            return self._grouped_proj_with_bias(
                gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids
            )
        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._expert_proj(sorted_tokens, gate_attr, offs, output_dtype)
        up = self._expert_proj(sorted_tokens, up_attr, offs, output_dtype)
        gate_bias = getattr(self, f"{gate_attr}_bias", None)
        up_bias = getattr(self, f"{up_attr}_bias", None)
        if (
            self.ep_size == 8
            and gate.is_cuda
            and gate.numel()
            and fused_glu_enabled()
            and gate_bias is not None
            and up_bias is not None
            and gate.dtype == up.dtype == gate_bias.dtype == up_bias.dtype == torch.bfloat16
            and all(t.is_contiguous() for t in (gate, up, gate_bias, up_bias, sorted_expert_ids))
        ):
            gated = ExpertBiasedGLU.apply(gate, up, gate_bias, up_bias, sorted_expert_ids, self._gptoss_glu)
        else:
            if gate_bias is not None:
                gate = gate + MoEExpertBiasGather.apply(gate_bias, sorted_expert_ids)
            if up_bias is not None:
                up = up + MoEExpertBiasGather.apply(up_bias, sorted_expert_ids)
            gated = self._gptoss_glu(gate, up)
        return self._grouped_proj_with_bias(gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids)

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        # MoEExpertBiasGather's backward is an atomic-free GEMM: index_add's value, no bf16 atomic.
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """The expert activation over a synthetic ``[T, 2M]``, in the operand layout the compute path hands it."""
        if not hasattr(self, "gate_up_proj") and (self._use_grouped_mm or self.expert_tp_size > 1):
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
            return self._gptoss_glu(gate, up)
        return self._gptoss_glu.interleaved(gate_up)
