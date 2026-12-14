# opt-nemotron · Nemotron-3.5-Lightning-30B-A3B on eight H100s: 16.9% less launch-to-exit time; 32k now fits

**Team lead:** @hgnzheng

Across the 9 benchmark workloads (sequence length × batch size) both builds can run on eight NVIDIA H100 80GB GPUs, our build cut summed launch-to-exit time from 952.8 s to 791.5 s, or 16.9% (54 launches, medians of three repeats). Steady-state throughput rose from 5,621.9 to 8,077.0 tokens/s per GPU, a geometric-mean speedup of 1.4367×. Largest gains: 1.576× (8,192 tokens, batch 1), 1.551× (16,384, batch 1) and 1.537× (1,024, batch 16). At 32,768 tokens stock Halo (commit `12fac07e1422`) runs out of memory; our build trains at 8,771.9 tokens/s per GPU within 65.0 GiB. All 9 pass the benchmark's 7 equivalence checks.

![8 × NVIDIA H100 80GB HBM3 training throughput (1.437×): stock Halo 5,622 vs our build 8,077 tokens/s/GPU plus 1 longer newly fitting workload](figures/fig_v45_opt_nemotron.svg)

*Tokens/s per GPU, geometric mean over the 9 of 10 workloads both builds can run on 8 × NVIDIA H100 80GB HBM3.*

## GPU SFT sweep (`nemotron-3.5-lightning-sft-ep8`)

| Workload | Stock tok/s/GPU | Ours tok/s/GPU | Speedup | Stock GiB | Ours GiB | Stock launch-to-exit | Ours launch-to-exit | Fits |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| seq 1k, batch 1 | 2,226.4 | 2,673.9 | 1.201× | 36.0 | 36.3 | 66.2 s | 59.8 s | both |
| seq 1k, batch 16 | 7,118.6 | 10,941.3 | 1.537× | 50.3 | 64.7 | 111.3 s | 90.8 s | both |
| seq 2k, batch 1 | 4,026.5 | 5,247.3 | 1.303× | 36.0 | 38.8 | 67.2 s | 61.9 s | both |
| seq 2k, batch 12 | 7,247.5 | 10,565.7 | 1.458× | 61.1 | 55.7 | 138.0 s | 111.9 s | both |
| seq 4k, batch 1 | 5,686.1 | 8,258.9 | 1.452× | 36.4 | 48.3 | 72.0 s | 65.1 s | both |
| seq 4k, batch 7 | 7,204.6 | 10,416.0 | 1.446× | 66.5 | 61.1 | 154.6 s | 122.0 s | both |
| seq 8k, batch 1 | 6,443.2 | 10,157.4 | 1.576× | 39.6 | 56.3 | 86.1 s | 73.3 s | both |
| seq 8k, batch 3 | 6,957.2 | 10,076.9 | 1.448× | 61.1 | 60.1 | 142.3 s | 113.3 s | both |
| seq 16k, batch 1 | 6,605.2 | 10,243.9 | 1.551× | 50.3 | 61.8 | 115.1 s | 93.4 s | both |
| seq 32k, batch 1 | OOM | 8,771.9 | – | – | 65.0 | – | – | ours only |
*All shared rows pass 7/7 numerical equivalence checks. Launch-to-exit is the median of three launches per build.*

## FP32-accurate dot products on BF16 Tensor Cores

Nemotron interleaves Mamba-2 state-space layers with mixture-of-experts layers. The Mamba-2 scan (SSD in the code) computes each chunk's output rows as dot products of 32-bit floating-point (FP32) values. Tensor Cores, the GPU's fast matrix units, multiply 16-bit (BF16) inputs; rounding an FP32 value once to BF16 discards bits the FP32 result needs.

We round twice. `a0` is `a` rounded to BF16, and `a1` is the remainder `a − a0` rounded to BF16; `b` is split the same way. Three BF16 Tensor Core products accumulate `a0·b0 + a1·b0 + a0·b1` in FP32; `a1·b1` is dropped.

In Triton's CPU interpreter we compared the kernel with an IEEE FP32 reference (tolerance 2e-6 absolute, 1e-5 relative). On a 391-token input with document boundaries, 0 of 50,048 output values fell outside tolerance (largest error 1.68e-6). The check ran on the commit that added the kernel (`542ab6c50786`), the parent of the submitted commit; the submitted tree asserts the same tolerances in its unit tests.

The submitted commit (`f24d53741e29`) makes `HALO_NEMOTRON_GRAPH=ssd` the default. Each input shape runs eagerly once, is captured as a CUDA graph on the next call and replayed afterwards, with live inputs copied into buffers the graph owns.

We did not measure the kernel and the graph replay separately. Peak memory rose on 6 of the 9 shared workloads, most at 8,192 tokens, batch 1 (39.6 to 56.3 GiB), and fell on 3. We reused the stock FlashAttention, Liger Kernel, DeepEP, DeepGEMM, and `quack` kernels shipped inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## CPU data preparation (separate benchmark rows)

| CPU phase | Hardware | Stock Halo | Our build | Speedup | Workloads |
|---|---|---:|---:|---:|---:|
| Tokenization | 16 CPUs | 4.36M tokens/s | 50.60M tokens/s | 11.603× | 1/1 |
| Data processing | 16 CPUs | 4,089 rows/s | 41,322 rows/s | 10.105× | 1/1 |

On 16 pinned CPUs (100,000 FineWeb-Edu documents, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` tokenizer, 3 interleaved repeats), tokenization ran 11.603× faster and full data processing ran 10.105× faster (launch-to-exit wall time fell from 85.4 to 61.3 seconds with identical token digests). The data-processing figure includes tokenization, so the two CPU ratios should not be multiplied. Both CPU phases were measured on the submitted commit `f24d53741e29`.

## Limits

- Peak GPU memory rose on 6 of the 9 shared workloads (by up to 16.7 GiB, from 39.6 to 56.3 GiB at 8,192 tokens, batch 1) and fell on 3.
- Both CPU data-preparation phases (see [COMPARISONS.md](COMPARISONS.md)) were measured directly on the submitted commit `f24d53741e29`.

## Reproduction

Check out `f24d53741e29cc33fb1fde09037ddd89a6201ee6` and use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

```sh
python3 scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 1024x1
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

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: lovable
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: opt-nemotron

**Status:** Three-repeat GPU comparison measured on the submitted commit.

## License and scope

Target model weights follow the base model license (`openmdw-1.1`, https://openmdw.ai/license/1-1/). Halo optimization code follows the repository license.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
