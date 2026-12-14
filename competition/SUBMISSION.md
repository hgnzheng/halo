# opt-meta · Muse-Glimmer-30B SFT on eight H100s: 53.8% less launch-to-exit time, and 8k to 32k sequences now fit

**Team lead:** @hgnzheng

Across the 5 benchmark workloads that stock Halo can run on eight NVIDIA H100 80GB GPUs, our build cut summed launch-to-exit time from 1,083.1 s to 500.4 s: 582.7 s saved, or 53.8% (medians of three interleaved repeats per build, 30 launches). Steady-state throughput rose from 449.9 to 1,810.8 tokens/s per GPU, a geometric-mean speedup of 4.0245×.

Three workloads account for most of the gain. Where stock Halo allocates 64.6 to 74.9 GiB, its throughput drops to between 198.8 and 396.7 tokens/s per GPU; there our build is 5.574×, 6.019×, and 10.204× faster and saves 61.0% to 68.1% of launch-to-exit time. On the two smallest workloads it is 1.816× and 1.698× faster and saves 4.7% and 5.5%.

Two changes reduce memory. We recompute the soft-cap `tanh` activations in a single tiled pass and no longer save them, which removes a 98.66 MiB buffer per full tile on each rank. A planner then sets FSDP2 weight residency and complete-layer activation checkpointing jointly. Sequences of 8,192, 16,384, and 32,768 tokens now train within 56.4 to 59.2 GiB; stock Halo runs out of memory on all three. All 7 numerical equivalence checks passed on the five shared workloads against stock Halo (commit `12fac07e1422`).

![8 × NVIDIA H100 80GB HBM3 training throughput (4.024×): stock Halo 450 vs our build 1,811 tokens/s/GPU plus 3 longer newly fitting workloads](figures/fig_v45_opt_meta.svg)

*Tokens/s per GPU, geometric mean over the 5 of 8 workloads both builds can run on 8 × NVIDIA H100 80GB HBM3.*

## GPU SFT sweep (`muse-glimmer-30b-sft-tp2`)

| Workload | Stock tok/s/GPU | Ours tok/s/GPU | Speedup | Stock GiB | Ours GiB | Stock launch-to-exit | Ours launch-to-exit | Fits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| seq 1k, batch 1 | 666.2 | 1,209.5 | 1.816× | 54.8 | 58.5 | 89.3 s | 85.1 s | both |
| seq 1k, batch 7 | 396.7 | 2,211.3 | 5.574× | 74.9 | 56.5 | 300.0 s | 113.3 s | both |
| seq 2k, batch 1 | 984.4 | 1,671.7 | 1.698× | 57.8 | 59.3 | 97.4 s | 92.0 s | both |
| seq 2k, batch 3 | 356.5 | 2,145.9 | 6.019× | 71.5 | 56.7 | 278.6 s | 108.6 s | both |
| seq 4k, batch 1 | 198.8 | 2,029.0 | 10.204× | 64.6 | 60.2 | 317.8 s | 101.4 s | both |
| seq 8k, batch 1 | OOM | 2,112.4 | – | – | 56.4 | – | – | ours only |
| seq 16k, batch 1 | OOM | 2,292.8 | – | – | 59.2 | – | – | ours only |
| seq 32k, batch 1 | OOM | 2,163.7 | – | – | 57.2 | – | – | ours only |
*All shared rows pass 7/7 numerical equivalence checks. Launch-to-exit is the median of three launches per build.*

## What changed

- **Tiled soft-cap `tanh` recomputation:** recomputes soft-cap `tanh` activations in a single tiled pass rather than saving them, removing a 98.66 MiB buffer per full tile on each rank.
- **Joint residency and checkpointing planner** (`checkpoint_budget.py` and `residency.py`): sets FSDP2 weight residency and complete-layer activation checkpointing jointly with tensor-parallel decoder replay, so 8,192-, 16,384-, and 32,768-token sequences now fit within 56.4 to 59.2 GiB.
- **Fused kernels:** fuses NVRTC RMSNorm-SwiGLU, attention-gate, and clip-AdamW kernels.

We did not measure these changes separately. We reused the stock FlashAttention, Liger Kernel, DeepGEMM, and `quack` kernels shipped inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## CPU data preparation (separate benchmark rows)

| CPU phase | Hardware | Stock Halo | Our build | Speedup | Workloads |
|---|---|---:|---:|---:|---:|
| Tokenization | 16 CPUs | 3.87M tokens/s | 16.87M tokens/s | 4.366× | 1/1 |
| Data processing | 16 CPUs | 3,638 rows/s | 32,289 rows/s | 8.876× | 1/1 |

On 16 pinned CPUs (100,000 FineWeb-Edu documents, `meta-models/Muse-Glimmer-30B` tokenizer, 3 interleaved repeats), tokenization ran 4.366× faster and full data processing ran 8.876× faster (launch-to-exit wall time fell from 82.2 to 58.5 seconds with identical token digests). The data-processing figure includes tokenization, so the two CPU ratios should not be multiplied. Both CPU phases were measured on the submitted commit `49bc07bd9dcd`.

## Limits

- The speedup and time saved cover five workloads. Stock Halo runs out of memory on the other three (8,192, 16,384, and 32,768 tokens).
- Both CPU data-preparation phases (see [COMPARISONS.md](COMPARISONS.md)) were measured directly on the submitted commit `49bc07bd9dcd`.

## Reproduction

Check out `49bc07bd9dcd980b275af3660e81516ea14fef5b` and use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

```sh
python3 scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-tp2 --point 1024x1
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

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-tp2
- Best-use tracks: lovable
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: opt-meta

**Status:** Three-repeat GPU comparison measured on the submitted commit.

## License and scope

Target model weights follow the base model license (`Apache-2.0`). Halo optimization code follows the repository license.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
