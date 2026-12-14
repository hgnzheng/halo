# Architecture and Modularity: `opt-gemma` (`google/gemma-4-26B-A4B-it`)

- **Base commit:** `12fac07e14228bdd873c2dd06283f4f0325bb36f`
- **Submitted commit:** `83f325014e168d4c178c6771be8a3218db36ceee`
- **Reference workload:** `gemma4-26b-a4b-sft-ep8` (8 × NVIDIA H100 80GB, EP=8; locked 3-repeat GPU training speedup `1.3909×` across 5 shared workloads; 8k, 16k, and 32k fit 3/3 repeats at `54.3`, `50.0`, and `55.8 GiB`)
- **Protected-harness diff check:** `0` files modified under `scripts/benchmarks/reference/**` or `tests/common/**`
- **Import-layering check:** `tests/cpu/conventions/test_import_layering.py` — **16/16 passed** (942 subtests; acyclic imports across `halo.distributed` and `halo.model_loading.parallel`, layer-table compliance, sharding-agnostic boundary preserved, environment reads routed through Halo env helpers)

## Responsibility-Grouped File and LOC Map

Counts below come directly from `git diff --numstat 12fac07e1422..83f325014e16` (133 files: 67 added, 66 modified; `+18,777` / `-502` lines; production code under `halo/` is 84 files, `+12,191` / `-445`; tests account for 32.7% of added lines).

| Layer / Responsibility | Files (Added / Mod) | Added | Removed | Primary Modules |
|---|---:|---:|---:|---|
| Data & CPU pipeline | 15 (11 / 4) | +1,825 | -46 | `halo/data/preprocessed/{gemma_bpe.c,gemma_bpe.py,gemma_bulk.py,bulk_text.py,dense_batches.py,packed_text.py,packing.py,parquet_strings.py,scatter.c}`, `text_batch.py` |
| Kernels & optimizer | 29 (23 / 6) | +5,311 | -94 | `halo/kernels/gemma4_{flash512,fused_ops,graph,perf,residual,tiled_ce,compact_ce,ragged_wgrad,retention,attention_policy}.py`, `global_masked_softmax.py`, `lowp/gemma4_{dense,expert_fp8}.py`, `cuda_nvrtc/{adamw,experts}.cu` |
| Parallelism & communication | 12 (3 / 9) | +1,427 | -29 | `halo/distributed/expert_parallel/moe_layer/{backward_overlap,compute,layer}.py`, `deepep/{collective_ep,gemma4_low_latency,backends,dispatcher}.py`, `families/gemma4.py`, `fsdp.py` |
| Model, loading & loss | 12 (3 / 9) | +1,746 | -152 | `halo/models/gradient_checkpointing.py`, `halo/models/attention/sdpa_flex_sliding.py`, `halo/model_loading/liger/{gemma4_decoder,gemma4_flce,dispatch}.py`, `lazy_safetensors/staging.py`, `tokenizer_backend.py` |
| Trainer, memory & callbacks | 16 (4 / 12) | +1,882 | -124 | `halo/trainers/parallelism/{gemma4_activations,grad_clipping,grad_sync}.py`, `halo/trainers/loop/{gemma4_targets,step_guard}.py`, `halo/runtime/device_caps.py`, `halo/env.py`, `halo/callbacks/moe_metrics.py` |
| Scripts & profiling | 2 (1 / 1) | +337 | -0 | `scripts/training/sft.py`, `scripts/profiling/gemma4_step.py` |
| Tests (CPU & GPU) | 35 (22 / 13) | +6,132 | -29 | 12 Gemma-4 kernel/CUDA/attention/tiled tests, 5 CPU data tests, 6 EP8/activation/prefetch tests, 2 optimizer tests, 3 GPU parity tests |
| Docs & submission metadata | 12 (0 / 12) | +117 | -28 | `agent-docs/{models/gemma4,data/dataset-preparation,reference/*}.md`, `competition/{SUBMISSION.md,submission.yaml}` |
| **Total** | **133 (67 / 66)** | **+18,777** | **-502** | **0 protected harness files touched** |

## Composition with Halo Abstractions

1. **Breaking the C++/Python `KVSharingDict` reference cycle (`halo/models/gradient_checkpointing.py`):** PyTorch's reentrant checkpoint holds Halo's `in_scope` closure on a C++ autograd node; when an uncheckpointed Gemma 4 layer writes a gradient-tracking tensor into `shared_kv_states`, a reference loop keeps each step's autograd graph alive across C++. Adding nine lines in `scoped_checkpoint_func` (`target = None` inside `finally:` unless retaining the graph) drops 16,384-token peak memory from 64.8 GiB (2/3 fit) to 50.0 GiB (3/3 fit) and 8,192-token peak memory from 58.0 to 54.3 GiB.
2. **Gemma-4 CPU tokenizer and C99 packer (`halo/data/preprocessed/gemma_bpe.c`, `gemma_bpe.py`, `gemma_bulk.py`, `scatter.c`):** SentencePiece/BPE bulk tokenization and C99 batch packing sit inside Halo's preprocessing layer. On 16 pinned CPUs, tokenization runs `7.785×` faster and full data processing runs `6.737×` faster (launch-to-exit time down from 82.8 s to 56.1 s) with identical token IDs and sequence lengths across all 3 repeats.
3. **EP=8 gated dispatch and activation management (`halo/distributed/expert_parallel/deepep/gemma4_low_latency.py`, `halo/trainers/parallelism/gemma4_activations.py`):** Low-latency expert dispatch, backward overlap (`backward_overlap.py`), and graph capture gate explicitly on `ep_size == 8` via `halo/runtime/device_caps.py` and `halo/env.py`. Smaller world sizes use Halo's standard path.
4. **Register-clean Triton and NVRTC kernels (`halo/kernels/gemma4_*.py`, `halo/kernels/cuda_nvrtc/`):** Packed Triton routing cuts SM90a register usage from 157 to 125 registers per thread. Tiled supervised cross-entropy (`gemma4_tiled_ce.py`, `gemma4_flce.py`) shrinks cached warm-up weights from 220 MiB to 0.6875 MiB.
5. **Attention and Liger dispatch (`halo/models/attention/sdpa_flex_sliding.py`, `halo/model_loading/liger/gemma4_decoder.py`):** Sliding-window attention and fused decoder norms register through Halo's existing attention selection and Liger dispatch tables rather than altering shared model abstractions.
6. **No benchmark monkey-patching:** `scripts/benchmarks/reference/**` and `tests/common/**` are unmodified. `scripts/training/sft.py` adds 10 lines to attach the Gemma-4 execution path cleanly.

## Verification

- `pytest tests/cpu/conventions/test_import_layering.py`: 16 passed (942 subtests) on commit `83f325014e16` with zero cyclic imports, strict layer-table compliance, and env-helper discipline.
- Locked 3-repeat H100 benchmark (`83f325014e16`): `1.3909×` geometric mean (`4,626.1 -> 6,434.3` tok/s/GPU) across 5 shared workloads (7/7 equivalence checks passed on every repeat), summed launch-to-exit `393.3 -> 369.7 s` (`-6.0%`), and 8k/16k/32k sequences fitting 3/3 repeats.
