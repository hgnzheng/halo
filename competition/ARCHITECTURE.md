# Architecture and Modularity: `opt-inkling` (`thinkingmachines/Inkling-2-Mini`)

- **Base commit:** `12fac07e14228bdd873c2dd06283f4f0325bb36f`
- **Submitted commit:** `5f562185e38194a017965481557cf6707a6bf825`
- **Reference workload:** `inkling2-mini-sft-lora-1gpu` (1 × NVIDIA H200 141GB)
- **Protected-harness diff check:** `0` files modified under `scripts/benchmarks/reference/**` or `tests/common/**`
- **Import-layering check:** `tests/cpu/conventions/test_import_layering.py` — **16/16 passed** (acyclic imports across `halo.distributed` and `halo.model_loading.parallel`, layer-table compliance, sharding-agnostic boundary preserved, environment reads routed through Halo env helpers)

## Responsibility-Grouped File and LOC Map

Counts below come directly from `git diff --numstat 12fac07e1422..5f562185e381` (86 files: 59 added, 27 modified; `+13,477` / `-189` lines; production code under `halo/` is 66 files, `+10,604` / `-184`; tests account for 14.9% of added lines).

| Layer / Responsibility | Files (Added / Mod) | Added | Removed | Primary Modules |
|---|---:|---:|---:|---|
| Data & CPU pipeline | 10 (5 / 5) | +866 | -37 | `halo/data/preprocessed/{bulk_text,packed_text,packing,parquet_strings}.py`, `arrow_table.py`, `tokenizer_backend.py` |
| Kernels & optimizer | 32 (27 / 5) | +6,434 | -51 | `halo/kernels/{halo_fp8_frozen_moe,inkling_triton_kernels_v5,inkling_residual,inkling_sink_attention,inkling_chunked_head,inkling_fast_packed_gemm,inkling_loop_lora,inkling_w7}.py`, `adamw_bf16.py` |
| Parallelism & communication | 3 (0 / 3) | +324 | -3 | `halo/distributed/expert_parallel/families/inkling2.py`, `shared_experts_layer.py`, `parallelism_config.py` |
| Model, loading & loss | 15 (10 / 5) | +2,546 | -90 | `halo/models/families/inkling2_{replay,messages,trunk,banks,gate,loss,w7,bindings,graph}.py`, `attention/inkling2_relative_flex.py`, `model_loading/parallel/inkling_mini_banks.py` |
| Trainer, memory & callbacks | 6 (2 / 4) | +434 | -3 | `halo/callbacks/inkling_fp8_moe.py`, `halo/runtime/adaptive_plan.py`, `halo/configs/parallelism_arguments.py`, `halo/trainers/sft.py`, `hardware.py` |
| Scripts & profiling | 4 (3 / 1) | +756 | -1 | `scripts/training/sft.py`, `scripts/benchmarks/{bench_inkling_fp8_experts,bench_inkling_kernels,score_inkling_ab}.py` |
| Tests (CPU & GPU) | 13 (12 / 1) | +2,010 | -2 | 9 Inkling kernel/loop/head/offset/replay tests, 2 CPU data tests, optimizer & adaptive-plan tests |
| Docs & submission metadata | 3 (0 / 3) | +107 | -2 | `agent-docs/{models/inkling2,data/dataset-preparation,reference/configuration-reference}.md` |
| **Total** | **86 (59 / 27)** | **+13,477** | **-189** | **0 protected harness files touched** |

## Composition with Halo Abstractions

1. **Model-family decomposition (`halo/models/families/inkling2_*.py`):** Inkling-2-Mini's looped transformer architecture is factored into nine family modules (`inkling2_banks`, `bindings`, `gate`, `graph`, `loss`, `messages`, `replay`, `trunk`, `w7`). This keeps `halo/models/families/inkling2.py` concise (`+204/-17`) and isolates looped-visit reuse and message-gate replay from other model families.
2. **Callback-managed FP8 frozen MoE (`halo/callbacks/inkling_fp8_moe.py`, `halo/kernels/halo_fp8_frozen_moe.py`):** During LoRA fine-tuning, a Halo callback and loader hook (`halo/model_loading/parallel/inkling_mini_banks.py`) prepare and dispatch frozen base MoE expert banks. LoRA parameter updates remain unchanged and pass all 7 equivalence checks across 3 repeats (`3.3727×` geometric-mean speedup).
3. **Kernel modularity (`halo/kernels/inkling_*.py`):** Dedicated modules separate sink attention (`inkling_sink_attention.py`), chunked LM head (`inkling_chunked_head.py`, `inkling_head_tiles.py`), looped LoRA (`inkling_loop_lora.py`), packed grouped GEMM (`inkling_fast_packed_gemm.py`, `inkling_grouped_dx.py`, `inkling_fp8_dx.py`), norms/residuals (`inkling_norm.py`, `inkling_residual.py`, `inkling_gate_norm.py`), and dynamic convolutions (`inkling_conv.py`, `inkling_dynamic_conv.py`). Each module has standalone CPU parity tests.
4. **CPU data pipeline (`halo/data/preprocessed/`):** Parallel Parquet string extraction, multithreaded tokenization, and fast packing plug directly into Halo's dataset-preparation path with bit-identical token outputs.
5. **No benchmark monkey-patching:** `scripts/benchmarks/reference/**` and `tests/common/**` are untouched. `scripts/training/sft.py` changes by `+10/-1` lines to attach the Inkling callback and execution plan through Halo's standard trainer setup.

## Verification

- `pytest tests/cpu/conventions/test_import_layering.py`: 16 passed with zero cyclic imports and full layer-table adherence.
- Static reachability audit across all 44 new `halo/` modules confirms `0` unreferenced production modules (every module is referenced either by the training entrypoint or by the dataset-preparation CLI).
