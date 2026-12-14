# ft-meta · Muse-Glimmer-30B forecasts clinical trial results: 70.63% to 78.18% on 773 held-out questions

**Team lead:** @hgnzheng

We fine-tuned Muse-Glimmer-30B to forecast clinical trial results. Each question gives a trial's protocol as it was registered and asks whether the trial met its primary endpoint. The 773 test questions come from 274 trials with outcome dates from 2026-06-02 to 2026-12-08, after the base model's stated knowledge cutoff of 2026-01-04; 3 questions carry no date.

Averaged over 3 evaluation seeds, accuracy rose from 70.63% (0.706339) for the base model to 78.18% (0.781803) for the fine-tuned model: +7.55 points, 95% CI +1.79 to +13.37 (trial-grouped bootstrap, 20,000 resamples). On the 268 yes/no questions from Summer 2026, macro-F1 rose from 58.63% to 77.98% (+19.35 points, CI +9.70 to +28.61).

GPT-6.3-Astra at its `xhigh` reasoning setting scores 77.49% macro-F1 on that Summer panel. The difference, +0.50 points (CI -6.44 to +6.56), is too uncertain to rank the two models. On accuracy over all 773 questions Astra is ahead: 80.34% at `xhigh` and 82.41% at `max`.

On 400 general-skill questions, three of four tasks fell: GSM8K from 94.33% to 89.00%, BFCL from 89.58% to 85.83%, and IFEval from 86.25% to 81.67%. MMLU-Pro rose from 26.19% to 50.71%, so the aggregate rose from 67.92% to 73.50%.

![Muse-Glimmer-30B base vs fine-tuned: Summer F1 58.6% to 78.0%, Fall F1 58.7% to 73.7%, general skills 67.9% to 73.5%](figures/fig_v45_ft_meta.svg)

*Three-seed calibrated macro-F1 on Summer 2026 (268 yes/no questions) and Fall 2026 (436 yes/no questions), and 400-question general-skills accuracy for fine-tuned Muse-Glimmer-30B.*

## Results

| | Base | Fine-tuned | Change (95% CI) | Astra `xhigh` | Astra `max` | Astra-Healthcare `xhigh` |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy, all 773 questions | 70.63% | 78.18% | +7.55 | – | – | – |
| Macro-F1, Summer 2026 (268) | 58.63% | 77.98% | +19.35 (+9.70 to +28.61) | 77.49% | 78.26% | 79.37% |
| Macro-F1, Fall 2026 (436) | 58.67% | 73.72% | +15.04 | 74.05% | 77.78% | 74.52% |
| Macro-F1, Live 2026 (34) | 39.56% | 63.57% | +24.02 | 73.51% | 79.25% | 73.51% |
| Macro-F1, Development 2025 (used for selection) | 51.33% | 71.54% | +20.21 | – | – | – |

Under frozen development temperature calibration (`fits.json`), Summer 2026 Brier loss fell from 0.2393 to 0.1610 and Fall 2026 Brier loss fell from 0.2175 to 0.1656. Fall 2026 had a 25.69% positive base rate versus 63.00% in Development 2025, which separates accuracy from macro-F1. Summer 2026 contains 303 questions from 107 trials: 268 yes/no questions (268 from 103 trials after removing disqualified question 124) plus 35 three-option questions; eight trials span two panels, giving 274 distinct trials across all 773 questions.

| General skill (questions) | Base | Fine-tuned | Change |
|---|---:|---:|---:|
| GSM8K (100) | 94.33% | 89.00% | -5.33 |
| BFCL (80) | 89.58% | 85.83% | -3.75 |
| IFEval (80) | 86.25% | 81.67% | -4.58 |
| MMLU-Pro (140) | 26.19% | 50.71% | +24.52 |
| All 400 | 67.92% | 73.50% | +5.58 |

Development 2025 selection chose the offline checkpoint (`offline/merged`, 364 updated projections). Separate online RL runs logged 2,400 live White Circle reviews on `ft-meta` across round 1 (1,200 reviews, 27 updates) and round 2 (1,200 reviews, 38 updates; 91 of 300 argmax sets changed, 65 disjoint; see [white_circle_live_rl_evidence.md](white_circle_live_rl_evidence.md)). An earlier completion-wrapper arithmetic regression is documented in [gsm8k_4arm_diagnostic.json](gsm8k_4arm_diagnostic.json).

## Limits

- GPT-6.3-Astra is ahead on pooled accuracy (80.34% at `xhigh`, 82.41% at `max`, against 78.18%). On Summer macro-F1 the interval is too wide to rank the two models (+0.50 points, 95% CI −6.44 to +6.56).
- GSM8K, BFCL, and IFEval each fell by 3.75 to 5.33 points.
- Fall 2026 labels were set by a two-of-three vote that included GPT-5.2; per-voter tallies were not kept.
- The weights and training inputs are not yet public. We ran the exact evaluation command once per seed on two H100 GPUs; each fine-tuned seed finished in 105-119 s after 138-143 s of setup (limit 7,100 s). Repeat runs changed single-seed scores by up to 0.26 pp, so the receipt keeps the original per-seed scores.

## Evaluation protocol and audit notes

`competition/judge.py` presents each registered trial protocol, averages next-token probabilities across cyclic option orderings under development-fitted temperatures (`fits.json`), and evaluates 773 held-out 2026 questions (274 distinct trials) plus 400 general-skill questions (MMLU-Pro, IFEval, GSM8K, BFCL).

| Model or panel | Verified release, cutoff, or outcome-date window |
|---|---|
| Base model (`meta-models/Muse-Glimmer-30B`) | August 2026 release; knowledge cutoff 2026-01-04 (model card) |
| Summer 2026 held-out (303 questions, 107 trials) | Earliest evidence date 2026-06-02; latest 2026-09-16 (300/303 dated, 3 missing) |
| Fall 2026 held-out (436 questions, 141 trials) | Earliest registry `results_first_post_date` 2026-09-01; latest 2026-11-30 (436/436 dated) |
| Live 2026 held-out (34 questions, 34 trials) | Earliest registry `results_first_post_date` 2026-11-16; latest 2026-12-08 (34/34 dated) |

- **Fall 2026 labels.** All 436/436 Fall endpoints have registry posting dates (2026-09-01 to 2026-11-30) and were set by a two-of-three majority vote that included GPT-5.2; per-voter tallies were not kept. Across our 38-model evaluation matrix, the top two Fall models (Muse-Spark-Open and Muse-Spark-1.3) are non-GPT models.
- **Fresh trials and fixed seeds.** `judge.py` scores the frozen 773-question panel. To score new trials, rebuild `tokens.json.gz`, `panel.json`, and `protocol.json` with `competition/training/encode.py`; the counts checked in `scoring.py` change with the panel. Fixed seeds (`0, 1, 2`) select pre-built per-seed prompt orderings. Because clinical accuracy averages deterministic next-token log-probabilities across cyclic option orderings, seed-to-seed accuracy variation is small and can match across seeds.
- **General-skills templates and cap.** `competition/judge.py` sends identical prompt templates and decoding limits from `tokens.json.gz` to base and fine-tuned models (960-token cap on GSM8K and BFCL; length truncation scores empty). Base MMLU-Pro (`26.19%`) reflects single-token answer-letter scoring with no chat-format answer prefix; the base model frequently puts its first token elsewhere.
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
python3 -B competition/judge.py --config competition/recipe.yaml --model "${MODEL:-HargenZ/ft-meta}" --role "${ROLE:-finetuned}" --seed "${SEED:?set SEED to 0, 1 or 2}" --out "${OUT:-results}"
```

Base command:

```sh
python3 -B competition/judge.py --config competition/recipe.yaml --model "meta-models/Muse-Glimmer-30B" --role base --seed "${SEED:?set SEED to 0, 1 or 2}" --out "${OUT:-results_base}"
```

Set VLLM_SERVER_URL to a compatible server root or its /v1 endpoint and use the served model name. Without a server the evaluator loads MODEL in vLLM on two assigned GPUs.

## Training

Training runs our Halo fork (`12fac07e1422` plus `competition/`) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`competition/training/eq_worker.py` on `halo.models`, `halo.runtime`, `halo.trainers`; full dataset setup and stage commands in [STAGES.md](training/STAGES.md)):

```sh
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-meta sft &&
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-meta &&
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-meta offline &&
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-meta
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

We used Lovable to build the trial explorer and checked six sections locally at two screen widths. Four Nebius Token Factory models (muse-spark-open, DeepSeek-V4-Pro-0813, Kimi-K3.1-Pro, GLM-5.4) were among the generators of our SFT rows and preference pairs. White Circle reviewed 2,400 sampled clinical forecasts on ft-meta against eight rules across round 1 (1,200 matched to 27 updates) and round 2 (1,200 matched to 38 updates). Zeroing only the policy term changed the highest-reward answer set on 91 of 300 prompts (65 disjoint; export SHA-256 c3253d44b947). Of the project's 4,953 live reviews, 2,400 were on this submission. Another 2,400 ran on ft-nemotron, and 153 code-security reviews ran on an earlier GPT-OSS code model, not the submitted ft-gpt-oss checkpoint. 1,112 calls returned errors and were excluded (0.00% local substitution). These online policy-feedback runs are distinct from the selected offline checkpoint (offline/merged).

## Track and release status

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: lovable, nebius, white-circle
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: ft-meta

**Status:** Three-seed held-out clinical evaluation verified; exact-command judge timings measured separately (see Limits).

## License and scope

Trained weights follow the base model license (`Apache-2.0`). Clinical trial forecasts are for research evaluation only and are not medical advice or a diagnostic tool.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
