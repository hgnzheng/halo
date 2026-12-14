# opt-inkling · Inkling 2 Mini: 3.3727× faster training and 32k tokens on one H200

**Team lead:** @hgnzheng

On one H200, our Inkling 2 Mini adapter-training step ran 3.3727× faster across the nine workloads both builds could run. At 32,768 tokens and batch size one, stock Halo ran out of memory. Our build finished at 6,311 tokens/s with a peak allocation of 110.1 GiB.

![1 H200 comparison: stock Halo 2,420 vs our build 8,162 tokens/s/GPU across nine shared workloads, and out of memory vs 110.1 GiB at 32k by 1](figures/fig_v45_opt_inkling.svg)

*Tokens/s per GPU, geometric mean over the nine workloads both builds can run. At 32,768 tokens only our build finished.*

## What changed

Inkling 2 Mini trains low-rank adapters (LoRA) in bfloat16 with FP8 disabled. Stock Halo runs the trunk eagerly and computes the language-model head over the whole sequence. Our revision replays the trunk as a CUDA graph and computes the head and its loss in chunks. At 1,024 tokens and batch size one, throughput rose from 1,112 to 5,805 tokens/s/GPU (5.220×).

## Results

| Phase | Hardware | Stock Halo | Our build | Speedup | Workloads |
|---|---|---:|---:|---:|---:|
| Supervised training step | 1 × NVIDIA H200 | 2,420 tokens/s/GPU | 8,162 tokens/s/GPU | 3.3727× | 9/10 |
| Tokenization | 16 CPUs | 4.40M tokens/s | 29.84M tokens/s | 6.778× | 1/1 |
| Data processing | 16 CPUs | 3,795 rows/s | 28,393 rows/s | 7.481× | 1/1 |

At 8,192 tokens and batch size one, peak allocation rose from 84.2 to 118.7 GiB. The memory benefit depends on the workload. The CPU comparison uses the Inkling 2 Small tokenizer (`thinkingmachines/Inkling-2-Small`). Preparing 100,000 documents took 38.9 seconds from launch to exit with stock Halo and 17.7 seconds with our build, and token IDs and sequence lengths matched across all three runs per version. That time includes tokenization.

## Reproduction

Check out `5f562185e381405544ae8727fbeb4be17c72bdb9` and use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The benchmark reports the geometric mean of per-workload throughput ratios and counts changes inside the noise margin as ties.

```sh
python3 scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 1024x1
```

[COMPARISONS.md](COMPARISONS.md) gives the three-repeat commands for all three phases. A separate hardware reproduction is still pending. The training report uses relative output directories. The receipt includes checksums for the original and distributed reports.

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

We used Lovable to build the trial explorer and checked six sections at 360 and 1,360 px. On Modal (1x NVIDIA H200 141GB), we ran the opt-inkling 3-repeat benchmark (3.3727x over 9/10 shared workloads plus 32,768x1 at 110.1 GiB). Modal also ran three ft-inkling base H200 judge timing runs (807.0 to 923.9 s eval, about 0.9 hours total). Hugging Face Jobs (1x NVIDIA H200 141GB) ran ft-inkling Stage A+B LoRA training and three matched adapter H200 judge timing runs.

## Track and release status

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: lovable, modal
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: opt-inkling

**Status:** Three-repeat GPU comparison measured on the submitted commit.

## License and scope

Target model weights follow the base model license (`Apache-2.0`). Halo optimization code follows the repository license.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
