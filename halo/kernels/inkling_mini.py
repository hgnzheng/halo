"""Kernel choices for this training process, resolved before the Mini weight load."""

from halo.env import env_flag, env_str

DEFAULT_W9_POLICY = "visits"
DEFAULT_W8_GC = 48


def use_fp8_layer(mode, index, depth):
    """layers_mid keeps the first and last two physical decoder layers in BF16."""
    if mode == "adaptive":
        # Resolve the launch size before placement. Selected layers keep that precision.
        return 6 <= index < 14
    return mode != "off" and (mode != "layers_mid" or 2 <= index < depth - 2)


def fp8_active(mode, tokens):
    """An installed FP8 bank owns all batch sizes, including evaluation."""
    return mode != "off" and tokens >= 0


class MiniKernelOptions:
    def __init__(self, hopper_sft=False, *, portable_sft=False):
        portable_sft = portable_sft or hopper_sft
        requested = env_flag("HALO_OPT_INKLING_WAVE5", True)
        self.wave6 = portable_sft and env_flag("HALO_OPT_INKLING_WAVE6", True)
        triton_attn = hopper_sft and env_flag("HALO_OPT_INKLING_TRITON_ATTN", True)
        self.packed_gemm = env_str("HALO_OPT_INKLING_PACKED_GEMM", "stock") if portable_sft else "stock"
        self.allocator_limit = None
        precision = (env_str("HALO_INKLING_FP8") or "").strip() if portable_sft else ""
        if precision not in ("", "0", "1"):
            raise ValueError("HALO_INKLING_FP8 must be 0 (BF16) or 1 (FP8 frozen experts)")
        if not hopper_sft and (precision == "1" or self.packed_gemm != "stock"):
            raise ValueError("Mini FP8 and the optional packed kernels require Hopper. Use BF16 and stock packing.")
        self.fp8_moe_mode = "full" if precision == "1" else "off"
        self.fp8_projections = "both"
        self.fp8_moe = self.fp8_moe_mode != "off"
        self.wave5 = portable_sft and (requested or self.wave6 or triton_attn)
        self.loop_graph = portable_sft and env_flag("HALO_OPT_INKLING_LOOP_GRAPH", True)

        self.w8_gc = int(env_str("HALO_OPT_INKLING_W8_ADAPTIVE_GC", str(DEFAULT_W8_GC))) if self.loop_graph else 0
        self.measured_tapes = self.loop_graph and env_flag("HALO_OPT_INKLING_W13_MEASURED_TAPES", True)
        self.hybrid_tapes = env_flag("HALO_OPT_INKLING_W13_HYBRID_RETENTION", True)
        self.optim_graph = self.loop_graph and env_flag("HALO_OPT_INKLING_W13_OPTIMIZER_GRAPH", True)
        self.budget_dx = False  # One FP8 bank, two reusable transpose workspaces.
        self.direct_dx = self.loop_graph and env_flag("HALO_OPT_INKLING_DIRECT_DX", False)
        self.dense_fp8 = False  # Attention and message projections stay in their original precision.
        self.quack_norm = hopper_sft and self.loop_graph and env_flag("HALO_OPT_INKLING_QUACK_NORM", False)
        self.static_head = self.loop_graph and env_flag("HALO_OPT_INKLING_STATIC_HEAD", False)
        self.quack_head = hopper_sft and self.loop_graph and env_flag("HALO_OPT_INKLING_QUACK_HEAD", False)
        self.w9_policy = env_str("HALO_OPT_INKLING_W9_POLICY", DEFAULT_W9_POLICY) if self.loop_graph else "visits"
        if self.w9_policy not in {"visits", "gate", "experts", "mixed"}:
            raise ValueError("W9 checkpoint policy must be visits, gate, experts or mixed")
        if not 0 <= self.w8_gc <= 48:
            raise ValueError("HALO_OPT_INKLING_W8_ADAPTIVE_GC must be a retained-visit cap in [0, 48]")
        self.w8_chunked_head = portable_sft and env_flag("HALO_OPT_INKLING_W8_CHUNKED_LM_HEAD", True)

        def feature(name):
            return self.loop_graph and self.wave6 and env_flag(f"HALO_OPT_INKLING_W6_{name}", True)

        self.w6_attention = self.loop_graph and triton_attn and env_flag("HALO_OPT_INKLING_W6_ATTENTION", True)
        self.w6_close = (
            self.loop_graph
            and (self.wave6 or self.w6_attention)
            and env_flag("HALO_OPT_INKLING_W6_ALLCLOSE", True)
        )
        self.w6_block = feature("BLOCK")
        self.w6_cache = self.w6_block and feature("BLOCK_CACHE")
        self.w6_values = self.w6_cache and feature("BLOCK_VALUES")
        self.w6_message = feature("MESSAGE")
        self.w6_batch = self.w6_message and feature("MESSAGE_BATCH")
        self.w6_conv = feature("CONV")
        self.w6_gate = feature("GATE")
        self.w6_rmsnorm = feature("RMSNORM")
        self.w7_clip = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_CLIP", True)
        self.w7_output_gate = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_OUTPUT_GATE", True)
        self.w7_gate_pair = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_GATE_PAIR", True)
        self.w7_rms_rows = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_RMS_ROWS", True)
        self.w7_lora_split = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_LORA_SPLIT", True)
        self.w9_attention = self.w6_attention and env_flag("HALO_OPT_INKLING_W9_ATTN_SAVED_PROBS", True)
        self.w7_attn_tile = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_ATTN_TILE", True)
        self.w7_router = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_ROUTER", True)
        self.w7_route_sort = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_ROUTE_SORT", True)
        self.w7_dynamic_conv = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_DYNAMIC_CONV", True)
        self.w13_sink_backward = self.w9_attention and env_flag("HALO_OPT_INKLING_W13_SINK_BACKWARD", False)
        self.w13_residual_tiled = self.w6_block and env_flag("HALO_OPT_INKLING_W13_RESIDUAL_TILED", False)
        self.w13_conv = self.w7_dynamic_conv and env_flag("HALO_OPT_INKLING_W13_CONV", False)
        self.w13_head_graph = (
            self.w8_chunked_head and self.loop_graph and env_flag("HALO_OPT_INKLING_W13_HEAD_GRAPH", True)
        )
        self.w7_batch2 = self.loop_graph and self.wave6 and env_flag("HALO_OPT_INKLING_W7_BATCH2", True)
        self.wave5_adam = portable_sft and env_flag("HALO_OPT_INKLING_WAVE5_ADAM", self.wave5)
        self.fuse_lora = self.loop_graph and env_flag("HALO_OPT_INKLING_FUSE_LORA", True)
        self.loop_gradients = (
            self.fuse_lora and self.w7_lora_split and env_flag("HALO_OPT_INKLING_LOOP_GRADIENTS", True)
        )
        self.fuse_swiglu = self.loop_graph and env_flag("HALO_OPT_INKLING_FUSE_SWIGLU", True)
        if self.wave6:
            self.fuse_lora = self.fuse_lora and feature("LORA")
            self.fuse_swiglu = self.fuse_swiglu and feature("SWIGLU")
        self.frozen_bwd = hopper_sft and env_flag("HALO_OPT_INKLING_FROZEN_BWD", False)
        if self.packed_gemm not in ("stock", "wave4", "sm90_v2"):
            raise ValueError("HALO_OPT_INKLING_PACKED_GEMM must be stock, wave4 or sm90_v2")
        self.message_cache = env_flag("HALO_OPT_INKLING_MESSAGE_CACHE", True)
        self.batch_msg_read = int(env_str("HALO_OPT_INKLING_BATCH_MSG_READ", "12"))
        if self.batch_msg_read not in (1, 3, 6, 12):
            raise ValueError("HALO_OPT_INKLING_BATCH_MSG_READ must be 1, 3, 6 or 12")
        self.expert_epilogue = hopper_sft and env_flag("HALO_OPT_INKLING_EXPERT_EPILOGUE_FUSE", False)
        self.mask_cache = env_flag("HALO_OPT_INKLING_MASK_CACHE", True)
        self.frozen_saves = env_flag("HALO_OPT_INKLING_FROZEN_SAVES", True)
        self.liger_flce = env_flag("HALO_OPT_INKLING_LIGER_FLCE", False)
        self.batch_flex = env_flag("HALO_OPT_INKLING_BATCH_FLEX", self.w6_close)
        self.sm90_tile = env_str("HALO_OPT_INKLING_SM90_TILE", "128x64" if self.w6_close else "stock")
        self.swiglu = env_flag("HALO_OPT_INKLING_SWIGLU", portable_sft)
        self.batch_adam = env_flag("HALO_OPT_INKLING_BATCH_ADAM", self.wave5_adam)
        self.w13_pre_route_quant = hopper_sft and env_flag("HALO_OPT_INKLING_W13_PRE_ROUTE_QUANT", True)
        self.w13_row_ids = hopper_sft and env_flag("HALO_OPT_INKLING_W13_ROUTED_ROW_IDS", True)
        self.w13_quant_warps = int(env_str("HALO_OPT_INKLING_W13_QUANT_WARPS", "4")) if hopper_sft else 4
        self.w13_grouped = env_str("HALO_OPT_INKLING_W13_GROUPED", "auto") if hopper_sft else "native"
        if self.w13_quant_warps not in (4, 8) or self.w13_grouped not in ("native", "triton", "auto", "deepgemm"):
            raise ValueError("Expected 4 or 8 quantizer warps and auto, native, deepgemm or triton grouped backend")
        self.triton_gate = env_flag("HALO_OPT_INKLING_TRITON_GATE", False)
        self.conv4 = env_flag("HALO_OPT_INKLING_CONV4", False)
        self.cuda_graph = env_flag("HALO_OPT_INKLING_CUDA_GRAPH", False)


def count_dispatch(module, name):
    """Count selected implementations while constructing a full-loop graph."""
    counts = getattr(module, "_inkling_w6_dispatches", None)
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1


# Attention and optimizer modules can be imported before the script parses its arguments.
options = MiniKernelOptions()
