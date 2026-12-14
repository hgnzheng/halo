# opt-gpt-oss · GPT-OSS-20B on eight H100s: 1.170× throughput; 16k and 32k now fit

**Team lead:** @hgnzheng

On eight NVIDIA H100 80GB GPUs our build trains GPT-OSS-20B at 9,198.6 tokens/s per GPU, against 7,862.9 for stock Halo (commit `12fac07e1422`). That is a geometric-mean speedup of 1.170× (+16.99%) over the 7 shared workloads (sequence length × batch size) across three interleaved repeats, reaching 1.451× at 1,024 tokens, batch 1. All 7 shared workloads sit outside the noise margin and pass the benchmark's 7 numerical equivalence checks on every repeat. Summed launch-to-exit time across the 7 shared workloads fell from 454.1 s to 440.7 s (3.0%); about 36 to 37 s of each launch passes before step 1 finishes in both builds.

Stock Halo runs out of memory at 16,384 and 32,768 tokens. Our build fits both in 3 of 3 repeats, at 9,283.8 and 6,854.3 tokens/s per GPU within 61.0 and 62.0 GiB. Peak allocated memory also fell by 8.5 to 8.6 GiB on all four full-batch shared workloads (`1k×8`, `2k×4`, `4k×2`, and `8k×1`, from 58.4–58.6 GiB down to 49.9–50.0 GiB).

![8 × NVIDIA H100 80GB HBM3 training throughput (1.170×): stock Halo 7,863 vs our build 9,199 tokens/s/GPU plus 16k and 32k newly fitting workloads](figures/fig_v45_opt_gpt_oss.svg)

*Tokens/s per GPU, geometric mean over the 7 of 9 workloads both builds can run on 8 × NVIDIA H100 80GB HBM3.*

## GPU SFT sweep (`gpt-oss-20b-sft-ep8`)

| Workload | Stock tok/s/GPU | Ours tok/s/GPU | Speedup | Stock GiB | Ours GiB | Stock launch-to-exit | Ours launch-to-exit | Fits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| seq 1k, batch 1 | 3,364.8 | 4,882.3 | 1.451× | 23.9 | 27.2 | 55.6 s | 54.0 s | both |
| seq 1k, batch 8 | 10,234.9 | 11,469.2 | 1.121× | 58.6 | 50.0 | 69.6 s | 67.2 s | both |
| seq 2k, batch 1 | 6,472.1 | 7,756.2 | 1.198× | 28.4 | 30.7 | 57.4 s | 56.1 s | both |
| seq 2k, batch 4 | 10,121.7 | 11,287.1 | 1.115× | 58.4 | 49.9 | 70.4 s | 67.6 s | both |
| seq 4k, batch 1 | 8,769.0 | 9,821.1 | 1.120× | 38.5 | 37.5 | 61.0 s | 59.2 s | both |
| seq 4k, batch 2 | 9,913.8 | 11,028.3 | 1.112× | 58.5 | 49.9 | 69.2 s | 68.2 s | both |
| seq 8k, batch 1 | 9,474.5 | 10,495.4 | 1.108× | 58.5 | 49.9 | 70.9 s | 68.4 s | both |
| seq 16k, batch 1 | OOM | 9,283.8 | – | – | 61.0 | – | – | ours only |
| seq 32k, batch 1 | OOM | 6,854.3 | – | – | 62.0 | – | – | ours only |

*All 7 shared rows pass 7/7 numerical equivalence checks on every repeat. Launch-to-exit is the median of three launches per build.*

## How we fixed 32k fragmentation and multi-sequence parity

Two late bugs held this build back until we resolved both on commits `9bb63a2a` and `bf1530a4`:

- **In-place GLU backward and 32k allocator release (`9bb63a2a`):** Earlier builds fit 32,768 tokens in only 2 of 3 repeats. Uneven mixture-of-experts routing sent up to 2.22× uniform load to one rank, leaving 24.63 GiB fragmented in the CUDA caching allocator when a 3.12 GiB block was requested with 3.09 GiB free. We switched the gated linear unit (GLU) backward pass to a bit-exact in-place kernel and released fragmented cached segments between long-context steps. Peak memory dropped to 61.0 GiB at 16,384 tokens and 62.0 GiB at 32,768 tokens, fitting 3 of 3 repeats with zero OOMs.
- **Native RMSNorm and eager attention parity (`bf1530a4`):** On multi-sequence batches (`1024×8`), overriding `GptOssRMSNorm` with a fused residual norm kernel and running the packed non-graph attention path drifted slightly from stock Halo's step-1 loss and gradient norm. We kept `GptOssRMSNorm` on Halo's native FP32-weight-multiply `F.rms_norm` path and fell back to native `GptOssAttention.forward` whenever CUDA graph replay is inactive (`HALO_GPT_OSS_TRITON_ATTENTION=0` by default). That restored step-1 gradient-norm parity (69.1 vs 69.3 at `1k×8`; 72.8 vs 72.8 at `8k×1`) and passed all 7 numerical equivalence checks across all 7 shared workloads.

## What else changed

- **Shared expert placement and fused routing:** Each rank holds four experts; reusing placement metadata across all 24 layers removes 24 placement calls per step, and the narrower receive path avoids 16 block barriers per receive.
- **Attention graphs and layer-pipelined AdamW:** Single-sequence attention replays through CUDA graphs bound to each rank's primary context, paired with dynamic selective activation checkpointing and layer-pipelined BF16 AdamW updates.
- **Hopper and Blackwell compiler audit:** Across 248 CUDA and Triton builds compiled with CUDA 13.2 for SM90a, SM100a, SM103a, and SM120a, spilling builds fell from 56 to 0 on both default and fallback paths. Spill counts check how cleanly kernels compile, not runtime speed.

## CPU data preparation (separate benchmark rows)

| CPU phase | Hardware | Stock Halo | Our build | Speedup | Workloads |
|---|---|---:|---:|---:|---:|
| Tokenization | 16 CPUs | 4.07M tokens/s | 20.54M tokens/s | 5.041× | 1/1 |
| Data processing | 16 CPUs | 3,917 rows/s | 19,920 rows/s | 5.086× | 1/1 |

We ran three interleaved repeats on 16 pinned CPUs (100,000 FineWeb-Edu documents, `openai/gpt-oss-20b` tokenizer) on the exact submitted commit `bf1530a4ed5a`. Tokenization ran 5.041× faster (launch-to-exit 47.2 s to 26.9 s), and full data processing ran 5.086× faster (launch-to-exit 47.3 s to 26.8 s), with exact token-digest parity across all repeats. Full data processing includes tokenization, so the two CPU ratios overlap and should not be multiplied.

## Limits

- Peak allocated memory rose slightly on the two smallest shared workloads (`1k×1`: 23.9 to 27.2 GiB; `2k×1`: 28.4 to 30.7 GiB). On all four full-batch shared workloads, peak memory fell by 8.5 to 8.6 GiB, and 16k and 32k now fit.
- In `report.txt`, the unjudged optimizer update record shows 387 parameters on our build versus 435 on stock Halo because fused expert projections pack separate tensors into grouped tensors. Every repeat's update schedule matched the first base repeat, and all 7 judged checks passed on all 7 shared workloads.
- Both CPU data-preparation phases (see [COMPARISONS.md](COMPARISONS.md)) were measured directly on the submitted commit `bf1530a4ed5a`.

## Reproduction

Check out `bf1530a4ed5a9d291da18b409d0858d0cda73506` and use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The benchmark reports the geometric mean of per-workload throughput ratios and counts changes inside the noise margin as ties.

```sh
python3 scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 1024x1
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

For this optimization track, we built the interactive benchmark and trial explorer in Lovable ([live app](https://hargen-halo-showcase.lovable.app/), [GitHub repo](https://github.com/hgnzheng/halo-competition-showcase)) and checked six sections locally at two screen widths.

## Track and release status

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: lovable
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: opt-gpt-oss ([https://github.com/hgnzheng/halo](https://github.com/hgnzheng/halo))

**Status:** Three-repeat GPU and CPU-16 comparisons measured on the submitted commit `bf1530a4ed5a`.

## License and scope

Target model weights follow the base model license (`Apache-2.0`). Halo optimization code follows the repository license.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
