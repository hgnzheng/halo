# ft-gemma · Gemma 4 26B-A4B forecasts clinical trial results: 54.46% to 72.32% on 773 held-out questions

**Team lead:** @hgnzheng

We fine-tuned Gemma 4 26B-A4B to forecast clinical trial results. Each question gives a trial's protocol as it was registered and asks whether the trial met its primary endpoint. The 773 test questions come from 274 trials with outcome dates from 2026-06-02 to 2026-12-08; 3 questions carry no date. The base model has a disclosed pre-training cutoff of January 2025 (instruction-training cutoff unspecified).

Averaged over 3 evaluation seeds, accuracy rose from 54.46% (0.544631) for the base model to 72.32% (0.723157) for the fine-tuned model: +17.85 points, 95% CI +10.88 to +24.79 (trial-grouped bootstrap, 20,000 resamples). On the 436 yes/no questions from Fall 2026, macro-F1 rose from 48.82% to 68.60%. On the 268 from Summer 2026 it rose from 58.43% to 72.12%, but the interval reaches zero (+13.70 points, CI -0.10 to +28.04). GPT-6.3-Astra at its `xhigh` reasoning setting scores 77.49% on that Summer panel and 80.34% accuracy on all 773 questions.

On 400 general-skill questions, GSM8K fell from 99.00% to 90.67% and IFEval from 94.17% to 92.50%. BFCL rose from 70.83% to 93.75% and MMLU-Pro from 8.57% to 15.71%. The aggregate rose from 60.75% to 65.42%.

![Gemma 4 26B-A4B base vs fine-tuned: Summer F1 58.4% to 72.1%, Fall F1 48.8% to 68.6%, general skills 60.8% to 65.4%](figures/fig_v45_ft_gemma.svg)

*Three-seed calibrated macro-F1 on Summer 2026 (268 yes/no questions) and Fall 2026 (436 yes/no questions), and 400-question general-skills accuracy for fine-tuned Gemma 4 26B-A4B.*

## Results

| | Base | Fine-tuned | Change (95% CI) | Astra `xhigh` | Astra `max` | Astra-Healthcare `xhigh` |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy, all 773 questions | 54.46% | 72.32% | +17.85 | – | – | – |
| Macro-F1, Summer 2026 (268) | 58.43% | 72.12% | +13.70 (-0.10 to +28.04) | 77.49% | 78.26% | 79.37% |
| Macro-F1, Fall 2026 (436) | 48.82% | 68.60% | +19.78 | 74.05% | 77.78% | 74.52% |
| Macro-F1, Live 2026 (34) | 46.98% | 57.50% | +10.52 | 73.51% | 79.25% | 73.51% |
| Macro-F1, Development 2025 (used for selection) | 65.87% | 69.48% | +3.61 | – | – | – |

Under frozen development temperature calibration (`fits.json`), Summer 2026 Brier loss fell from 0.2223 to 0.1919 and Fall 2026 Brier loss fell from 0.3105 to 0.1738. Fall 2026 had a 25.69% positive base rate versus 63.00% in Development 2025, which separates accuracy from macro-F1. Summer 2026 contains 303 questions from 107 trials: 268 yes/no questions (268 from 103 trials after removing disqualified question 124) plus 35 three-option questions; eight trials span two panels, giving 274 distinct trials across all 773 questions.

| General skill (questions) | Base | Fine-tuned | Change |
|---|---:|---:|---:|
| GSM8K (100) | 99.00% | 90.67% | -8.33 |
| BFCL (80) | 70.83% | 93.75% | +22.92 |
| IFEval (80) | 94.17% | 92.50% | -1.67 |
| MMLU-Pro (140) | 8.57% | 15.71% | +7.14 |
| All 400 | 60.75% | 65.42% | +4.67 |

We switched the base model from `google/medgemma-2-26B-A4B-it` (released 2026-12-03, after the Summer and Fall outcome dates) to Apache-2.0 `google/gemma-4-26B-A4B-it` and closed empty thought blocks during training. Development 2025 selection chose a three-stage weight average (`soup/merged`, 115 updated projections, all 90 MoE router shards unchanged at byte level).

## Limits

- On Summer 2026 macro-F1, the 95% confidence interval reaches zero (+13.70 points, CI −0.10 to +28.04).
- GPT-6.3-Astra at `xhigh` is ahead on Summer macro-F1 (77.49% against 72.12%) and pooled accuracy (80.34% against 72.32%).
- GSM8K fell by 8.33 points (99.00% to 90.67%), and the base model's instruction-training cutoff is not stated by its publisher.
- The weights and training inputs are not yet public. We ran the exact evaluation command once per seed on two H100 GPUs; each fine-tuned seed finished in 62-65 s after 133-140 s of setup (limit 7,100 s). Repeat runs changed single-seed scores by up to 0.39 pp, so the receipt keeps the original per-seed scores.

## Evaluation protocol and audit notes

`competition/judge.py` presents each registered trial protocol, averages next-token probabilities across cyclic option orderings under development-fitted temperatures (`fits.json`), and evaluates 773 held-out 2026 questions (274 distinct trials) plus 400 general-skill questions (MMLU-Pro, IFEval, GSM8K, BFCL).

| Model or panel | Verified release, cutoff, or outcome-date window |
|---|---|
| Base model (`google/gemma-4-26B-A4B-it`) | 2026 release; January 2025 disclosed pre-training cutoff (subsequent instruction-training cutoff unspecified); rolled back from MedGemma 2 (2026-12-03 release) |
| Summer 2026 held-out (303 questions, 107 trials) | Earliest evidence date 2026-06-02; latest 2026-09-16 (300/303 dated, 3 missing) |
| Fall 2026 held-out (436 questions, 141 trials) | Earliest registry `results_first_post_date` 2026-09-01; latest 2026-11-30 (436/436 dated) |
| Live 2026 held-out (34 questions, 34 trials) | Earliest registry `results_first_post_date` 2026-11-16; latest 2026-12-08 (34/34 dated) |

- **Fall 2026 labels.** All 436/436 Fall endpoints have registry posting dates (2026-09-01 to 2026-11-30) and were set by a two-of-three majority vote that included GPT-5.2; per-voter tallies were not kept. Across our 38-model evaluation matrix, the top two Fall models (Muse-Spark-Open and Muse-Spark-1.3) are non-GPT models.
- **Fresh trials and fixed seeds.** `judge.py` scores the frozen 773-question panel. To score new trials, rebuild `tokens.json.gz`, `panel.json`, and `protocol.json` with `competition/training/encode.py`; the counts checked in `scoring.py` change with the panel. Fixed seeds (`0, 1, 2`) select pre-built per-seed prompt orderings. Because clinical accuracy averages deterministic next-token log-probabilities across cyclic option orderings, seed-to-seed accuracy variation is small and can match across seeds.
- **General-skills templates and cap.** `competition/judge.py` sends identical prompt templates and decoding limits from `tokens.json.gz` to base and fine-tuned models (960-token cap on GSM8K and BFCL; length truncation scores empty). Base MMLU-Pro (`8.57%`, below 10-option chance) reflects single-token answer-letter scoring with no chat-format answer prefix; the base model frequently puts its first token elsewhere.
- **Train–test overlap audit.** Full-corpus hashing across 33,233 training rows and 1,630 evaluation rows (0% truncated) found 0 exact prompt overlaps, 0 protocol-body overlaps, 0 NCT ID overlaps, and 0 alias-group overlaps (max 8-shingle Jaccard 0.1871).

## Decoding settings

`competition/judge.py` reads identical per-request settings from `competition/tokens.json.gz` for `--role base` and `--role finetuned`. The role selects only the frozen temperature in `fits.json`. Reasoning tokens count toward each task's output limit.

| Requests per seed | Tasks | `temperature` | `top_p` | `max_tokens` | Scored from |
|---:|---|---:|---:|---:|---|
| 3,740 | clinical (3,600), MMLU-Pro (140) | 1.0 | 1.0 | 1 | answer-letter log-probabilities |
| 256 | contrast (256; 128 counterfactual pairs from the training pool) | 0 | 1.0 | 1 | prompt log-probabilities |
| 180 | GSM8K (100), BFCL (80) | 0.2 | 0.95 | 960 | generated text |
| 80 | IFEval (80) | 0.2 | 0.95 | 2,048 | generated text |

The contrast rows are diagnostics and do not enter the score.

## Running one seed

Allowed seeds: `0`, `1`, or `2`. Run inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (4,256 requests/seed; 7,100 s post-setup cap). Fine-tuned command (defaults to the public checkpoint):

```sh
python3 -B competition/judge.py --config competition/recipe.yaml --model "${MODEL:-HargenZ/ft-gemma}" --role "${ROLE:-finetuned}" --seed "${SEED:?set SEED to 0, 1 or 2}" --out "${OUT:-results}"
```

Base command:

```sh
python3 -B competition/judge.py --config competition/recipe.yaml --model "google/gemma-4-26B-A4B-it" --role base --seed "${SEED:?set SEED to 0, 1 or 2}" --out "${OUT:-results_base}"
```

Set VLLM_SERVER_URL to a compatible server root or its /v1 endpoint and use the served model name. Without a server the evaluator loads MODEL in vLLM on two assigned GPUs.

## Training

Training runs our Halo fork (`12fac07e1422` plus `competition/`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`competition/training/eq_worker.py` on `halo.models`, `halo.runtime`, `halo.trainers`; full dataset setup and stage commands in [STAGES.md](training/STAGES.md)):

```sh
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-gemma sft &&
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma &&
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-gemma offline &&
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma &&
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-gemma online1 &&
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma &&
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma 6
```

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

We used Lovable to build the trial explorer and checked six sections locally at two screen widths. Four Nebius Token Factory models (muse-spark-open, DeepSeek-V4-Pro-0813, Kimi-K3.1-Pro, GLM-5.4) were among the generators of our SFT rows and preference pairs. We have no verified White Circle reviews for this model's training run.

## Track and release status

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: lovable, nebius
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: ft-gemma

**Status:** Three-seed held-out clinical evaluation verified; exact-command judge timings measured separately (see Limits).

## License and scope

Trained weights follow the base model license (`Apache-2.0`). Base `google/gemma-4-26B-A4B-it` is an Apache-2.0 release rather than a HAI-DEF restricted medical model. Clinical trial forecasts are for research evaluation only and are not medical advice or a diagnostic tool.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
