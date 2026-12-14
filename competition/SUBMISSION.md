# opt-hf · Qwen3.5-35B-A3B SFT on eight H100s: 39.9% less launch-to-exit time, and 4k and 8k sequences now fit

**Team lead:** @hgnzheng

Across the 2 benchmark workloads that stock Halo can run on eight NVIDIA H100 80GB GPUs, our build cut summed launch-to-exit time from 195.9 s to 117.8 s: 78.1 s saved, or 39.9% (medians of three interleaved repeats per build, 12 launches). It also trains two workloads that stock Halo cannot.

Stock Halo peaks at 71.6 GiB on 1,024- and 2,048-token sequences and runs out of memory at 4,096. We added a planner that decides, within a memory budget, which layers checkpoint their activations. We also captured the trunk, router, and linear-attention work in CUDA graphs and fused the routing and optimizer kernels. Peak memory on the two shared workloads fell to 66.1 and 67.3 GiB, and steady-state throughput rose from 843.7 to 3,838.2 tokens/s per GPU, a geometric-mean speedup of 4.5491×. Sequences of 4,096 and 8,192 tokens now train at 6,812.5 and 8,305.2 tokens/s per GPU within 66.5 and 68.9 GiB.

All 7 numerical equivalence checks passed on both shared workloads against stock Halo (commit `12fac07e1422`). The two newly fitting workloads have no stock run to compare with, so they add nothing to the time saved. Neither build fits 16,384 or 32,768 tokens.

![8 × NVIDIA H100 80GB HBM3 training throughput (4.549×): stock Halo 844 vs our build 3,838 tokens/s/GPU plus 2 longer newly fitting workloads](figures/fig_v45_opt_hf.svg)

*Tokens/s per GPU, geometric mean over the 2 of 6 workloads both builds can run on 8 × NVIDIA H100 80GB HBM3.*

## GPU SFT sweep (`qwen3.5-35b-a3b-sft-ep8`)

| Workload | Stock tok/s/GPU | Ours tok/s/GPU | Speedup | Stock GiB | Ours GiB | Stock launch-to-exit | Ours launch-to-exit | Fits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| seq 1k, batch 1 | 573.3 | 3,058.7 | 5.336× | 71.6 | 66.1 | 99.7 s | 58.0 s | both |
| seq 2k, batch 1 | 1,241.8 | 4,816.3 | 3.878× | 71.6 | 67.3 | 96.2 s | 59.8 s | both |
| seq 4k, batch 1 | OOM | 6,812.5 | – | – | 66.5 | – | – | ours only |
| seq 8k, batch 1 | OOM | 8,305.2 | – | – | 68.9 | – | – | ours only |
| seq 16k, batch 1 | OOM | OOM | – | – | – | – | – | neither |
| seq 32k, batch 1 | OOM | OOM | – | – | – | – | – | neither |
*All shared rows pass 7/7 numerical equivalence checks. Launch-to-exit is the median of three launches per build.*

## What changed

- **Memory-budgeted selective activation checkpointing** (`gradient_checkpointing_plan.py` and `device_caps.py`): chooses which layers checkpoint activations so 4,096- and 8,192-token workloads fit within 80 GiB where stock Halo ran out of memory.
- **CUDA graph capture:** captures the trunk, router, and GatedDeltaNet linear-attention work in CUDA graphs and reuses expert dispatch counts across 40 layers.
- **Fused routing and optimizer kernels:** fuses MoE route-permute and clip-AdamW kernels alongside two-chunk expert-parallel backward overlap.

We did not measure these changes separately. We reused the stock Flash Linear Attention (FLA), Liger Kernel, DeepEP, DeepGEMM, and `quack` kernels shipped inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## CPU data preparation (separate benchmark rows)

| CPU phase | Hardware | Stock Halo | Our build | Speedup | Workloads |
|---|---|---:|---:|---:|---:|
| Tokenization | 16 CPUs | 3.89M tokens/s | 50.92M tokens/s | 13.077× | 1/1 |
| Data processing | 16 CPUs | 3,570 rows/s | 34,130 rows/s | 9.560× | 1/1 |

On 16 pinned CPUs (100,000 FineWeb-Edu documents, `Qwen/Qwen3-4B-Instruct-2507` tokenizer, 3 interleaved repeats), tokenization ran 13.077× faster and full data processing ran 9.560× faster (launch-to-exit wall time fell from 45.6 to 22.1 seconds with identical token digests). The data-processing figure includes tokenization, so the two CPU ratios should not be multiplied. Both CPU phases were measured on the submitted commit `98b322020bbf`.

## Limits

- The speedup and time saved cover two workloads. Stock Halo cannot run the other four, and neither build fits 16,384 or 32,768 tokens.
- Both CPU data-preparation phases (see [COMPARISONS.md](COMPARISONS.md)) were measured directly on the submitted commit `98b322020bbf`.

## Reproduction

Check out `98b322020bbf8a67eed4c06327b535851ed3ca94` and use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

```sh
python3 scripts/benchmarks/reference/compare.py measure qwen3.5-35b-a3b-sft-ep8 --point 1024x1
```

[COMPARISONS.md](COMPARISONS.md) lists the three-repeat commands for all three phases.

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

- Track: opt-hf
- Model: Qwen/Qwen3.5-35B-A3B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3.5-35b-a3b-sft-ep8
- Best-use tracks: lovable
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: opt-hf

**Status:** Three-repeat GPU comparison measured on the submitted commit.

## License and scope

Target model weights follow the base model license (`Apache-2.0`). Halo optimization code follows the repository license.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
