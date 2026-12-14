# Architecture and Modularity: `opt-meta` (`meta-models/Muse-Glimmer-30B`)

- **Base commit:** `12fac07e14228bdd873c2dd06283f4f0325bb36f`
- **Submitted commit:** `49bc07bd9dcd6fb2a32258a997875325784cc4f4`
- **Reference workload:** `muse-glimmer-30b-sft-tp2` (8 × NVIDIA H100 80GB, TP=2 × DP=4)
- **Protected-harness diff check:** `0` files modified under `scripts/benchmarks/reference/**` or `tests/common/**`
- **Import-layering check:** `tests/cpu/conventions/test_import_layering.py` — **16/16 passed** (acyclic imports across `halo.distributed` and `halo.model_loading.parallel`, layer-table compliance, sharding-agnostic boundary preserved, environment reads routed through Halo env helpers)

## Responsibility-Grouped File and LOC Map

Counts below come directly from `git diff --numstat 12fac07e1422..49bc07bd9dcd` (83 files: 48 added, 35 modified; `+9,148` / `-184` lines; production code under `halo/` is 56 files, `+5,614` / `-159`; tests account for 37.8% of added lines).

| Layer / Responsibility | Files (Added / Mod) | Added | Removed | Primary Modules |
|---|---:|---:|---:|---|
| Data & CPU pipeline | 13 (7 / 6) | +1,056 | -47 | `halo/data/preprocessed/{bulk_text,dense_batches,packed_text,packing,parquet_strings}.py`, `scatter.c`, `tokenizer_backend.py` |
| Kernels & optimizer | 11 (9 / 2) | +1,306 | -19 | `halo/kernels/cuda_nvrtc/{activation,adam,runtime}.py`, `{fused_clip_adamw,fused_rmsnorm_swiglu,softcap}.cu`, `adamw_bf16.py` |
| Parallelism & communication | 15 (13 / 2) | +2,338 | -7 | `halo/distributed/tensor_parallel/muse_glimmer/{sft,replay,checkpoint_budget,loss,decoder,pointwise,projections,scores,vocabulary,residency,sequence_parallel,row_parallel}.py`, `fsdp.py` |
| Model, loading & loss | 5 (1 / 4) | +231 | -28 | `halo/model_loading/lazy_safetensors/{staging,materialization,meta_shell,conversion_selection}.py`, `attention/selection.py` |
| Trainer, memory & callbacks | 12 (2 / 10) | +683 | -58 | `halo/callbacks/muse_memory.py`, `halo/runtime/adaptive_plan.py`, `halo/trainers/{sft,loop/step_guard,parallelism/grad_clipping}.py`, `hardware.py` |
| Scripts & profiling | 1 (0 / 1) | +15 | -0 | `scripts/training/sft.py` |
| Tests (CPU & GPU) | 20 (16 / 4) | +3,459 | -6 | 10 Muse TP/SP/replay/vocab/residency tests, 3 CPU data tests, NVRTC, staging, adaptive plan, optimizer, trainer tests |
| Docs & submission metadata | 6 (0 / 6) | +60 | -19 | `agent-docs/{models/muse-glimmer,data/dataset-preparation,reference/*}.md`, `competition/{SUBMISSION.md,submission.yaml}` |
| **Total** | **83 (48 / 35)** | **+9,148** | **-184** | **0 protected harness files touched** |

## Composition with Halo Abstractions

1. **Cohesive tensor-parallel subpackage (`halo/distributed/tensor_parallel/muse_glimmer/`):** All Muse-Glimmer TP=2/SP optimizations live in 12 small modules (71–304 lines each) instead of modifying generic FSDP or transformer layers across the codebase. Dedicated files separate activation retention (`checkpoint_budget.py`), bounded recomputation (`replay.py`), sharded vocabulary loss (`vocabulary.py`, `loss.py`), projections (`projections.py`, `row_parallel.py`, `sequence_parallel.py`), residency (`residency.py`), and decoder/SFT wiring (`decoder.py`, `pointwise.py`, `scores.py`, `sft.py`).
2. **Memory callback and adaptive planner (`halo/callbacks/muse_memory.py`, `halo/runtime/adaptive_plan.py`):** Per-step memory budgeting and residency decisions hook into Halo's trainer callback lifecycle and runtime configuration layer. Peak HBM drops enough for 8k, 16k, and 32k sequences to fit on 8 × H100 where stock Halo ran out of memory, and launch-to-exit wall time falls by 53.8% across shared workloads.
3. **Fused NVRTC kernels (`halo/kernels/cuda_nvrtc/`):** Fused RMSNorm+SwiGLU (`fused_rmsnorm_swiglu.cu`), logit softcap (`softcap.cu`), and fused clip-AdamW (`fused_clip_adamw.cu`) compile through `runtime.py`. All 5 shared workloads pass 7/7 numerical equivalence checks across 3 repeats.
4. **CPU data pipeline and lazy checkpoint staging (`halo/data/preprocessed/`, `halo/model_loading/lazy_safetensors/staging.py`):** Parallel Parquet reading, multithreaded tokenization, C99 dense packing, and staged safetensors loading accelerate CPU data prep and cold-start loading without changing dataset digests or model state dictionaries.
5. **No benchmark monkey-patching:** `scripts/benchmarks/reference/**` and `tests/common/**` are unmodified. `scripts/training/sft.py` adds 15 lines to wire the Muse-Glimmer callback and execution plan cleanly.

## Verification

- `pytest tests/cpu/conventions/test_import_layering.py`: 16 passed with zero cyclic imports and full layer-table adherence.
- Static reachability audit across all 32 new `halo/` modules confirms `0` unreferenced production modules (all `.py`, `.cu`, and `.c` files are loaded by the training entrypoint, the dataset-preparation CLI, or the NVRTC/C loaders).
