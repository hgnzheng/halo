# opt-gemma · Gemma 4 26B-A4B on eight H100s: 1.391× throughput; 8k, 16k and 32k now fit

**Team lead:** @hgnzheng

On eight NVIDIA H100 80GB GPUs our build trains Gemma 4 26B-A4B at 6,434.3 tokens/s per GPU, against 4,626.1 for stock Halo (commit `12fac07e1422`). That is a geometric-mean speedup of 1.391× over the 5 shared workloads (sequence length × batch size) across three interleaved repeats. All 5 pass the benchmark's 7 equivalence checks on every repeat. Summed launch-to-exit time fell from 393.3 s to 369.7 s (6.0%); about 50 s of each launch passes before the first step ends, in both builds.

Stock Halo runs out of memory at 8,192, 16,384 and 32,768 tokens. Our build fits all three in 3 of 3 repeats, at 5,377.8, 3,656.2 and 2,074.7 tokens/s per GPU within 54.3, 50.0 and 55.8 GiB. Peak memory fell on all 5 shared workloads.

![8 × NVIDIA H100 80GB HBM3 training throughput (1.391×): stock Halo 4,626 vs our build 6,434 tokens/s/GPU plus 3 longer newly fitting workloads](figures/fig_v45_opt_gemma.svg)

*Tokens/s per GPU, geometric mean over the 5 of 8 workloads both builds can run on 8 × NVIDIA H100 80GB HBM3.*

## GPU SFT sweep (`gemma4-26b-a4b-sft-ep8`)

| Workload | Stock tok/s/GPU | Ours tok/s/GPU | Speedup | Stock GiB | Ours GiB | Stock launch-to-exit | Ours launch-to-exit | Fits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| seq 1k, batch 1 | 2,460.1 | 3,174.7 | 1.290× | 34.0 | 32.1 | 73.8 s | 71.5 s | both |
| seq 1k, batch 4 | 5,722.7 | 8,701.8 | 1.521× | 63.3 | 54.9 | 80.1 s | 73.8 s | both |
| seq 2k, batch 1 | 4,296.8 | 6,125.2 | 1.426× | 44.7 | 41.0 | 76.9 s | 72.3 s | both |
| seq 2k, batch 2 | 6,246.8 | 8,399.9 | 1.345× | 65.0 | 56.8 | 80.2 s | 75.2 s | both |
| seq 4k, batch 1 | 5,606.7 | 7,758.5 | 1.384× | 68.8 | 54.9 | 82.3 s | 76.9 s | both |
| seq 8k, batch 1 | OOM | 5,377.8 | – | – | 54.3 | – | – | ours only |
| seq 16k, batch 1 | OOM | 3,656.2 | – | – | 50.0 | – | – | ours only |
| seq 32k, batch 1 | OOM | 2,074.7 | – | – | 55.8 | – | – | ours only |
*All shared rows pass 7/7 numerical equivalence checks. Launch-to-exit is the median of three launches per build.*

## Why 16,384 tokens fit only twice in three

One commit earlier (`e47f41aaf9d0`), 16,384 tokens fit in 2 of 3 repeats and peaked at 64.8 GiB, so the benchmark rejected the comparison. A reference loop was keeping each step's autograd graph alive.

Halo wraps each checkpointed layer call in a closure, `in_scope`, which PyTorch's reentrant checkpoint stores on a C++ autograd node and calls again during the backward pass. In Gemma 4 the closure reaches `shared_kv_states`, a dictionary (`KVSharingDict`) through which layers share key/value states. When a later layer that is not checkpointed writes a gradient-tracking tensor into the dictionary, the references close a loop: autograd graph → checkpoint node → `in_scope` → layer → dictionary → tensor → autograd graph. One link is held in C++, where Python's garbage collector cannot follow it.

The fix adds nine lines to `scoped_checkpoint_func`. The closure keeps the layer in a variable, `target`, and a `finally:` block sets `target = None` once the recompute has finished, unless the graph is retained for another backward pass.

On the fixed commit (`83f325014e16`), 16,384 tokens fit in 3 of 3 repeats and peak at 50.0 GiB; the peak at 8,192 tokens fell from 58.0 to 54.3 GiB.

## What else changed

- **Sliding-window attention and fused kernels:** combines Mode-2 sliding-window FlashAttention at 1,024 tokens with FP32 probability retention, packed Triton expert placement (157 to 125 registers per thread on SM90a), and CUDA graph replay. It also shrinks cached warm-up weights from 220 MiB to 0.6875 MiB.
- **Expert-parallel guard:** graph capture and the low-latency expert dispatcher gate explicitly on eight-way expert parallelism (`ep_size == 8`); smaller groups use Halo's standard path.
- **Stock kernels reused:** FlashAttention, Liger Kernel, DeepEP, DeepGEMM, and `quack` shipped inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## CPU data preparation (separate benchmark rows)

| CPU phase | Hardware | Stock Halo | Our build | Speedup | Workloads |
|---|---|---:|---:|---:|---:|
| Tokenization | 16 CPUs | 3.46M tokens/s | 31.44M tokens/s | 9.099× | 1/1 |
| Data processing | 16 CPUs | 3,037 rows/s | 26,603 rows/s | 8.761× | 1/1 |

On 16 pinned CPUs (100,000 FineWeb-Edu documents, `google/gemma-4-26B-A4B-it` tokenizer, 3 interleaved repeats), tokenization ran 9.099× faster and full data processing ran 8.761× faster (launch-to-exit wall time fell from 84.8 to 54.0 seconds with identical token digests). The data-processing figure includes tokenization, so the two CPU ratios should not be multiplied. Both CPU phases were measured on the submitted commit `83f325014e16`.

## Limits

- Graph capture and the low-latency expert dispatcher require eight-way expert parallelism (`ep_size == 8`); smaller world sizes fall back to Halo's standard path.
- In `report.txt`, the unjudged step-1 gradient norm differs from stock Halo on the five shared workloads (319.3 vs 1,173.8 at 1,024 tokens, batch 1; 511.7 vs 417.4 at batch 4). All five pass all 7 judged equivalence checks on every repeat.
- Both CPU data-preparation phases (see [COMPARISONS.md](COMPARISONS.md)) were measured directly on the submitted commit `83f325014e16`.

## Reproduction

Check out `83f325014e168d4c178c6771be8a3218db36ceee` and use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The benchmark reports the geometric mean of per-workload throughput ratios and counts changes inside the noise margin as ties.

```sh
python3 scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep8 --point 1024x1
```

[COMPARISONS.md](COMPARISONS.md) gives the three-repeat commands for all three phases.

## Platforms used

Team lead: `@hgnzheng`

| Platform | What we used it for |
|---|---|
| Dedicated 8× NVIDIA H100 80GB node | Three-repeat optimization benchmarks (`opt-hf`, `opt-meta`, `opt-nemotron`, `opt-gemma`, `opt-gpt-oss`) and clinical post-training (`ft-meta` 49.98 min, `ft-gemma` 47.63 min, `ft-gpt-oss` 7.25 min) |
| Modal (1× NVIDIA H200 141GB) | `opt-inkling` 3-repeat benchmark (3.3727×) and three `ft-inkling` base H200 judge timing runs (base runs about 0.9 hours) |
| Hugging Face Jobs (1× NVIDIA H200 141GB) | `ft-inkling` Stage A+B LoRA training (83.83 min) and three matched adapter H200 judge timing runs (about 2.5 hours) |
| White Circle | Live policy-rule evaluation in Halo RL: 4,953 reviews (2,400 `ft-meta`, 2,400 a non-submitted Nemotron clinical run, 153 earlier GPT-OSS code model; 1,112 errors excluded; SHA-256 `c3253d44b947`) |
| Lovable | Interactive verification explorer and 38-model clinical trial workbench ([live app](https://hargen-halo-showcase.lovable.app/), [GitHub repo](https://github.com/hgnzheng/halo-competition-showcase)) |
| Nebius Token Factory | Four Nebius Token Factory models (`muse-spark-open`, `DeepSeek-V4-Pro-0813`, `Kimi-K3.1-Pro`, `GLM-5.4`) were among the generators of our SFT rows and preference pairs |
| Linkup (with ClinicalTrials.gov and PubMed) | Clinical trial protocol and public-evidence retrieval for benchmark construction (Firecrawl was used only in an earlier, unsubmitted code-security prototype) |
| Hugging Face | Model checkpoints, clinical training datasets, benchmark metadata, coding-agent trajectory archive, and static verification Space |

For this optimization track, we built the interactive benchmark and trial explorer in Lovable and checked five sections locally at two screen widths.

## Track and release status

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep8
- Best-use tracks: lovable
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: opt-gemma

**Status:** Three-repeat GPU comparison measured on the submitted commit.

## License and scope

Target model weights follow the base model license (`Apache-2.0`). Halo optimization code follows the repository license.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
