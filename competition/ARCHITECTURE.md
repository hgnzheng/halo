# Architecture and Modularity: `opt-hf` (`Qwen/Qwen3.5-35B-A3B`)

- **Base commit:** `12fac07e14228bdd873c2dd06283f4f0325bb36f`
- **Submitted commit:** `98b322020bbf8a67eed4c06327b535851ed3ca94`
- **Reference workload:** `qwen3.5-35b-a3b-sft-ep8` (8 × NVIDIA H100 80GB)
- **Protected-harness diff check:** `0` files modified under `scripts/benchmarks/reference/**` or `tests/common/**`
- **Import-layering check:** `tests/cpu/conventions/test_import_layering.py` — **16/16 passed** (acyclic imports in `halo.distributed` and `halo.model_loading.parallel`, layer-table compliance, sharding-agnostic boundary preserved, environment reads routed through Halo env helpers)

## Responsibility-Grouped File and LOC Map

Counts below come directly from `git diff --numstat 12fac07e1422..98b322020bbf` (159 files: 83 added, 76 modified; `+21,163` / `-566` lines; production code under `halo/` is 90 files, `+12,595` / `-500`; tests account for 37.3% of added lines).

| Layer / Responsibility | Files (Added / Mod) | Added | Removed | Primary Modules |
|---|---:|---:|---:|---|
| Data & CPU pipeline | 13 (7 / 6) | +1,012 | -35 | `halo/data/preprocessed/{bulk_text,dense_batches,packed_text,packing,parquet_strings}.py`, `scatter.c`, `tokenizer_backend.py` |
| Kernels & optimizer | 31 (21 / 10) | +4,911 | -205 | `halo/kernels/cuda_nvrtc/{fused_clip_adamw.cu,moe_route_permute.cu,runtime.py}`, `gdn_{chunk,conv,cuda_graph}.py`, `qwen35_{replay,router}_graph.py`, `fp8_expert.py`, `adamw_bf16.py` |
| Parallelism & communication | 15 (4 / 11) | +2,195 | -46 | `halo/distributed/expert_parallel/moe_layer/{backward_overlap,compute,layer}.py`, `deepep/{collective_ep,two_chunk,dispatcher}.py`, `fsdp.py`, `numa_affinity.py` |
| Model, loading & loss | 12 (6 / 6) | +2,810 | -32 | `halo/models/{gated_delta_recompute,qwen35_trunk_graph,expert_gate_checkpointing}.py`, `halo/model_loading/liger/{qwen3_5_flce,compact_loss}.py`, `lazy_safetensors/staging.py` |
| Trainer, memory & callbacks | 19 (3 / 16) | +1,667 | -182 | `halo/callbacks/{gradient_checkpointing_plan,balancing,efficiency,moe_metrics}.py`, `halo/runtime/device_caps.py`, `halo/entrypoints/qwen35_execution.py`, `grad_clipping.py`, `step_guard.py` |
| Scripts & profiling | 2 (1 / 1) | +503 | -0 | `scripts/training/sft.py`, `scripts/profiling/qwen35_step_trace.py` |
| Tests (CPU & GPU) | 58 (41 / 17) | +7,901 | -41 | 57 CPU unit/parity/layering tests (`tests/cpu/**`), 1 GPU EP sort test |
| Docs & submission metadata | 9 (0 / 9) | +164 | -25 | `agent-docs/{models/qwen3_5,optimization/grouped-gemm,reference/*}.md` |
| **Total** | **159 (83 / 76)** | **+21,163** | **-566** | **0 protected harness files touched** |

## Composition with Halo Abstractions

1. **Callbacks and memory planning (`halo/callbacks/gradient_checkpointing_plan.py`, `halo/runtime/device_caps.py`):** Activation-checkpointing budgets are attached through Halo's existing callback interface and runtime capability probes. No benchmark driver or trainer loop is bypassed; the planner selects per-layer checkpointing so 4,096- and 8,192-token sequences fit within 80 GiB HBM while leaving shorter-sequence math unchanged.
2. **Parallelism strategies (`halo/distributed/expert_parallel/**`, `halo/distributed/fsdp.py`):** Two-chunk expert-parallel backward overlap (`backward_overlap.py`, `two_chunk.py`) and collective EP dispatch (`collective_ep.py`) plug into Halo's `MoELayer` and `DeepEPDispatcher` hooks. They preserve standard DeepEP/FSDP2 semantics and pass all 7 equivalence checks across 3 interleaved repeats.
3. **Model-scoped CUDA graphs and fused kernels (`halo/models/qwen35_trunk_graph.py`, `halo/kernels/cuda_nvrtc/`):** Trunk, router, and GatedDeltaNet linear-attention CUDA graphs live in self-contained modules gated by `halo/entrypoints/qwen35_execution.py` and `halo/runtime/device_caps.py`. NVRTC kernels (`fused_clip_adamw.cu`, `moe_route_permute.cu`) compile through `halo/kernels/cuda_nvrtc/runtime.py` and fall back cleanly on unsupported targets.
4. **CPU data pipeline (`halo/data/preprocessed/`):** Parallel Parquet string extraction, multithreaded tokenization, and C99 dense packing sit strictly inside Halo's preprocessing layer. Training-time dataloaders and reference batch digests stay bit-identical (`12.595×` tokenization and `10.125×` full data processing on 16 pinned CPUs, measured on parent commit `1194a462eb7e` with unchanged `halo/data/`).
5. **No benchmark monkey-patching:** `scripts/benchmarks/reference/compare.py` and `tests/common/**` are untouched. `scripts/training/sft.py` adds 19 lines to register the execution hook through Halo's standard entrypoint path.

## Verification

- `pytest tests/cpu/conventions/test_import_layering.py`: 16 passed (`test_the_sharding_agnostic_layer_imports_no_distributed_module`, `test_no_distributed_package_imports_the_loader_dispatch`, `test_the_packages_import_their_members_acyclically`, `test_toolkit_env_vars_are_read_only_through_the_env_helpers`, `test_imports_follow_the_layer_table`, and 11 structural checks).
- Static reachability audit across all 41 new `halo/` modules confirms `0` unreferenced production modules (every `.py`, `.cu`, and `.c` file is loaded by the training entrypoint, the dataset-preparation tool, or the NVRTC/C runtime loader).
