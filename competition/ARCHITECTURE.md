# Architecture and Modularity: `opt-nemotron` (`NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`)

- **Base commit:** `12fac07e14228bdd873c2dd06283f4f0325bb36f`
- **Submitted commit:** `f24d53741e299d4a57009cc86cc427d9b6f03999`
- **Reference workload:** `nemotron-3.5-lightning-sft-ep8` (8 × NVIDIA H100 80GB, EP=8)
- **Protected-harness diff check:** `0` files modified under `scripts/benchmarks/reference/**` or `tests/common/**`
- **Import-layering check:** `tests/cpu/conventions/test_import_layering.py` — **16/16 passed** (acyclic imports across `halo.distributed` and `halo.model_loading.parallel`, layer-table compliance, sharding-agnostic boundary preserved, environment reads routed through Halo env helpers)

## Responsibility-Grouped File and LOC Map

Counts below come directly from `git diff --numstat 12fac07e1422..f24d53741e29` (127 files: 68 added, 59 modified; `+14,453` / `-315` lines; production code under `halo/` is 84 files, `+9,444` / `-250`; tests account for 32.4% of added lines).

| Layer / Responsibility | Files (Added / Mod) | Added | Removed | Primary Modules |
|---|---:|---:|---:|---|
| Data & CPU pipeline | 13 (7 / 6) | +1,143 | -43 | `halo/data/preprocessed/{bulk_text,dense_batches,packed_text,packing,parquet_strings}.py`, `scatter.c`, `tokenizer_backend.py` |
| Kernels & optimizer | 32 (28 / 4) | +5,314 | -56 | `halo/kernels/nemotron_{ssd,mamba,experts,conv,gated_rms,graph,latency,activation,router,quack,wgrad}.py`, `cuda_nvrtc/{adamw,mamba,moe}.cu`, `ep8_fp8.py`, `pipelined_update.py`, `adamw_bf16.py` |
| Parallelism & communication | 11 (2 / 9) | +952 | -41 | `halo/distributed/expert_parallel/families/{nemotron_h,nemotron_backward}.py`, `deepep/{collective_ep,backends,dispatcher}.py`, `grad_reduce.py`, `fsdp.py` |
| Model, loading & loss | 16 (6 / 10) | +1,025 | -82 | `halo/models/{families/nemotron_h,nemotron_sac,mem_budget_planner}.py`, `halo/model_loading/liger/{nemotron_flce,sum_head,supervised_rows}.py`, `lazy_safetensors/staging.py` |
| Trainer, memory & callbacks | 12 (2 / 10) | +1,010 | -28 | `halo/callbacks/{nemotron_checkpointing,balancing}.py`, `halo/runtime/device_caps.py`, `halo/env.py`, `halo/trainers/{sft,loop/step_guard,parallelism/grad_sync}.py` |
| Scripts & profiling | 3 (2 / 1) | +232 | -0 | `scripts/training/sft.py`, `scripts/dev/{bench_nemotron_ssd,probe_nemotron_deepgemm}.py` |
| Tests (CPU & GPU) | 31 (21 / 10) | +4,683 | -10 | 9 Nemotron kernel/SSD/router/training tests, 2 CUDA NVRTC tests, 2 optimizer tests, 5 EP8/FSDP2/grad-reduce tests, 3 CPU data tests |
| Docs & submission metadata | 9 (0 / 9) | +94 | -55 | `agent-docs/{models/nemotron-h,data/dataset-preparation,reference/*}.md`, `competition/{SUBMISSION.md,submission.yaml}` |
| **Total** | **127 (68 / 59)** | **+14,453** | **-315** | **0 protected harness files touched** |

## Composition with Halo Abstractions

1. **Compensated BF16 Mamba-2 SSD kernels and CUDA graphs (`halo/kernels/nemotron_ssd.py`, `nemotron_mamba.py`, `nemotron_graph.py`):** Mamba-2 state-space duality (SSD) math, causal convolutions, and gated RMSNorm are isolated in dedicated kernel modules with a CUDA-graph runner controlled via `halo/env.py` (`HALO_NEMOTRON_GRAPH`). Compensated BF16 matrix products match IEEE FP32 across all 50,048 tested elements while eliminating 138 kernel launches per step.
2. **Memory-budgeted selective activation checkpointing (`halo/callbacks/nemotron_checkpointing.py`, `halo/models/nemotron_sac.py`, `mem_budget_planner.py`):** Checkpointing schedules attach through Halo's callback API. Sequences of 32,768 tokens now train at 8,771.9 tokens/s/GPU within 65.0 GiB HBM where stock Halo ran out of memory.
3. **EP=8 expert routing and pipelined optimizer (`halo/distributed/expert_parallel/families/nemotron_backward.py`, `halo/optimizers/pipelined_update.py`, `halo/kernels/cuda_nvrtc/`):** Fused NVRTC routing, Mamba epilogues, and clip-AdamW kernels compose with Halo's `DistributedSFTTrainer` and DeepEP backends. Every measured step across all 9 shared workloads (plus 32k fitting on our build) updates the exact same 378 parameters as stock Halo and passes 7/7 equivalence checks (`1.4367×` geometric-mean speedup).
4. **Fused supervised loss and CPU pipeline (`halo/model_loading/liger/nemotron_flce.py`, `halo/data/preprocessed/`):** Supervised-row compaction and sum-head projection integrate through Halo's Liger dispatch table; parallel CPU preprocessing preserves bit-identical token digests.
5. **No benchmark monkey-patching:** `scripts/benchmarks/reference/**` and `tests/common/**` are unmodified. `scripts/training/sft.py` adds 40 lines to wire the Nemotron checkpointing callback and execution flags cleanly.

## Verification

- `pytest tests/cpu/conventions/test_import_layering.py`: 16 passed (every environment variable read in `halo/env.py` follows Halo's env-helper convention; zero cyclic imports).
- Static reachability audit across 45 new `halo/` modules confirms 44 are referenced by the training entrypoint, dataset-preparation CLI, or NVRTC/C loaders (one 62-line helper, `halo/kernels/nemotron_deepep.py`, is unused at runtime and left untouched to preserve locked commit receipts).
