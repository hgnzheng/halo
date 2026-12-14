# ft-gpt-oss · GPT-OSS-20B forecasts clinical trial results

**Team lead:** @hgnzheng

Each question gives a clinical trial's registered protocol and asks whether the trial met its primary endpoint; the model answers with one option letter. Base GPT-OSS-20B scores 45.37% macro-F1 on the 808 yes/no questions of Development 2025 (227 trials).

We trained the answer letter directly. The prompt ends at the `final` channel header of Harmony, GPT-OSS's chat format, and the loss is cross-entropy plus 0.25 × Brier score over the logits of the legal option letters at that position. Training ran 80 steps in the Halo 1.3.0 image with rank-8 LoRA on the attention projections (all 48 expert routers frozen and byte-identical after merging). The 2,560 training rows are 2,240 option-letter rows from trials with results before 2025, 192 GSM8K training problems and 128 explanations kept only when their White Circle review raised no flag. No training trial appears in an evaluation set.

Averaged over 3 evaluation seeds, yes/no macro-F1 rose from 45.37% to 58.77% on Development 2025 (+13.40) and from 53.48% to 59.49% on Summer 2026 (+6.01). Fall 2026 rose from 46.54% to 58.17% (+11.63), and Latest 2026 rose from 50.99% to 61.55% (+10.56). Pooled 773-question accuracy moved from 67.92% (0.679172) to 70.38% (0.703752). No 2026 set was used to choose the checkpoint.

On 400 general questions accuracy moved from 52.75% to 53.58%: BFCL 62.92% → 69.17%, GSM8K 69.33% → 70.67%, IFEval 68.33% → 65.42%, MMLU-Pro 26.19% → 25.71%. The base model's three seeds alone range from 50.00% to 54.75%, wider than the +0.83 change.

![GPT-OSS-20B base vs fine-tuned: Summer F1 53.5% to 59.5%, Fall F1 46.5% to 58.2%, general skills 52.8% to 53.6%](figures/fig_v45_ft_gpt_oss.svg)

*Three-seed calibrated macro-F1 on Summer 2026 (268 yes/no questions) and Fall 2026 (436 yes/no questions), and 400-question general-skills accuracy for fine-tuned GPT-OSS-20B.*

## Results

| | Base | Fine-tuned | Change (95% CI) | Astra `xhigh` | Astra `max` | Astra-Healthcare `xhigh` |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy, all 773 questions | 67.92% | 70.38% | +2.46 | – | – | – |
| Macro-F1, Summer 2026 (268) | 53.48% | 59.49% | +6.01 | 77.49% | 78.26% | 79.37% |
| Macro-F1, Fall 2026 (436) | 46.54% | 58.17% | +11.63 | 74.05% | 77.78% | 74.52% |
| Macro-F1, Live 2026 (34) | 50.99% | 61.55% | +10.56 | 73.51% | 79.25% | 73.51% |
| Macro-F1, Development 2025 (used for selection) | 45.37% | 58.77% | +13.40 | – | – | – |

Under frozen development temperature calibration (`fits.json`), Summer 2026 Brier loss fell from 0.2469 to 0.2358 and Fall 2026 Brier loss fell from 0.2408 to 0.2228. Fall 2026 had a 25.69% positive base rate versus 63.00% in Development 2025, which separates accuracy from macro-F1. Summer 2026 contains 303 questions from 107 trials: 268 yes/no questions (268 from 103 trials after removing disqualified question 124) plus 35 three-option questions; eight trials span two panels, giving 274 distinct trials across all 773 questions.

| General skill (questions) | Base | Fine-tuned | Change |
|---|---:|---:|---:|
| GSM8K (100) | 69.33% | 70.67% | +1.34 |
| BFCL (80) | 62.92% | 69.17% | +6.25 |
| IFEval (80) | 68.33% | 65.42% | -2.91 |
| MMLU-Pro (140) | 26.19% | 25.71% | -0.48 |
| All 400 | 52.75% | 53.58% | +0.83 |

Training ran 80 steps of rank-8 LoRA on the attention projections (435.1 s / 7.25 min on 8 × H100) with all 48 MoE expert routers frozen and verified byte-identical after merging (`s25/merged`). The packaged `competition/judge.py` encodes the exact same 4,000/4,000 Harmony token IDs and offsets as the Stage 2.5 evaluator (verified in `evaluator_equivalence_receipt.json`).

## Limits

- Three-option questions did not improve. Macro-F1 stayed at 32.28% on Development 2025 (49 questions) and 31.31% on Summer 2026 (35), and the Summer 2026 Brier score worsened from 0.161 to 0.183.
- Option order matters more than before. Swapping the two options changes the predicted outcome on 38.94% of Development 2025 questions (base 28.09%), 41.17% of Summer 2026 (17.04%), 24.16% of Fall 2026 (12.61%) and 95.10% of Latest 2026 (75.49%).
- Latest 2026 has 34 questions. With the three seeds' probabilities averaged, its change is +2.57 points (95% CI −12.91 to +19.44, bootstrap over trials) and accuracy is 21 of 34, against 22 for the base. The same estimate gives +4.44 (+0.09 to +9.52) on Summer 2026 and +12.22 (+4.76 to +19.96) on Fall 2026.
- Open items: The weights and training inputs are not yet public. Three-option questions did not improve (32.28% Dev, 31.31% Summer), option-swap sensitivity rose, and the 34-question Latest 2026 bootstrap interval includes zero. Judge timings come from the Stage 2.5 evaluator run (token-identical to competition/judge.py on 4,000/4,000 requests). Running competition/judge.py directly took 46-47 s per seed after 126-130 s of setup.

## Evaluation protocol

Each question gives a trial protocol and asks whether the trial met its primary endpoint. The evaluator presents each answer once in each position, then averages its probability across those orderings. It uses the 2025 development questions to fit separate temperatures for two- and three-option questions, with both intercepts fixed at zero. The headline metric pools 773 held-out questions from 274 trials in the 2026 panels. Another 400 questions (MMLU-Pro, IFEval, GSM8K, BFCL) test general skills.

## Audit and reproducibility notes

| Model or panel | Verified release, cutoff, or outcome-date window |
|---|---|
| Base model (`openai/gpt-oss-20b`) | 2025 release; exact day-level cutoff not disclosed in the model card, predates all 2026 outcomes |
| Summer 2026 held-out (303 questions, 107 trials) | Earliest evidence date 2026-06-02; latest 2026-09-16 (300/303 dated, 3 missing) |
| Fall 2026 held-out (436 questions, 141 trials) | Earliest registry `results_first_post_date` 2026-09-01; latest 2026-11-30 (436/436 dated) |
| Live 2026 held-out (34 questions, 34 trials) | Earliest registry `results_first_post_date` 2026-11-16; latest 2026-12-08 (34/34 dated) |

- **Fall 2026 labels.** All 436/436 Fall endpoints have registry posting dates (2026-09-01 to 2026-11-30) and were set by a two-of-three majority vote that included GPT-5.2; per-voter tallies were not kept. Across our 38-model evaluation matrix, the top two Fall models (Muse-Spark-Open and Muse-Spark-1.3) are non-GPT models.
- **Fresh trials and fixed seeds.** `judge.py` scores the frozen 773-question panel. To score new trials, rebuild `tokens.json.gz`, `panel.json`, and `protocol.json` with `competition/training/encode.py`; the counts checked in `scoring.py` change with the panel. Fixed seeds (`0, 1, 2`) select pre-built per-seed prompt orderings. Because clinical accuracy averages deterministic next-token log-probabilities across cyclic option orderings, seed-to-seed accuracy variation is small and can match across seeds.
- **General-skills templates and cap.** `competition/judge.py` sends identical prompt templates and decoding limits from `tokens.json.gz` to base and fine-tuned models (960-token cap on GSM8K and BFCL; length truncation scores empty). MMLU-Pro uses single-token answer-letter scoring with no chat-format answer prefix.
- **Train–test overlap audit.** Full-corpus hashing across 33,233 training rows and 1,630 evaluation rows (0% truncated) found 0 exact prompt overlaps, 0 protocol-body overlaps, 0 NCT ID overlaps, and 0 alias-group overlaps (max 8-shingle Jaccard 0.1871).

## Decoding settings

`competition/judge.py` reads each request's settings from `competition/tokens.json.gz` and sends them unchanged for `--role base` and `--role finetuned`. The role only selects which development-fitted temperature rescales the clinical probabilities afterwards.

| Requests per seed | Tasks | `temperature` | `top_p` | `max_tokens` | Scored from |
|---:|---|---:|---:|---:|---|
| 3,484 | clinical (3,344), MMLU-Pro (140) | 1.0 | 1.0 | 1 | answer-letter log-probabilities |
| 256 | contrast (256; 128 counterfactual pairs from the training pool) | 0 | 1.0 | 1 | prompt log-probabilities |
| 260 | GSM8K (100), IFEval (80), BFCL (80) | 0.2 | 0.95 | 960 | generated text |

The contrast rows are diagnostics and do not enter the score.

Clinical and multiple-choice scoring uses the next answer-token probabilities. For generated answers, any reasoning text counts toward the task's output limit.

## Running one seed

Allowed seeds: `0`, `1`, or `2`. Use `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (4,000 requests per seed; 7,100 s post-setup cap). Fine-tuned command (defaults to the public checkpoint):

```sh
python3 -B competition/judge.py --config competition/recipe.yaml --model "${MODEL:-HargenZ/ft-gpt-oss}" --role "${ROLE:-finetuned}" --seed "${SEED:?set SEED to 0, 1 or 2}" --out "${OUT:-results}"
```

Base command:

```sh
python3 -B competition/judge.py --config competition/recipe.yaml --model "openai/gpt-oss-20b" --role base --seed "${SEED:?set SEED to 0, 1 or 2}" --out "${OUT:-results_base}"
```

Set VLLM_SERVER_URL to a compatible server root or its /v1 endpoint and use the served model name. Without a server the evaluator loads MODEL in vLLM on two assigned GPUs.

The evaluator times setup separately. It stops a seed at 7,100 seconds after setup and saves a timing report on success.

## Training

Training runs our Halo fork (Halo at `12fac07e1422` plus this branch's `competition/` folder) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The entry point `competition/training/stage25_direct_option_polish.py` builds on `halo.configs`, `halo.data`, `halo.distributed`, `halo.entrypoints`, `halo.model_loading`, `halo.models`, `halo.trainers`. First stage:

```sh
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.:competition/training torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29553 --nproc_per_node=8 \
  competition/training/stage25_direct_option_polish.py --worker-train --track ft-gpt-oss --lora-scope standard --train-yaml competition/training/s25_train.yaml --dataset competition/training/data/train.tokenized.jsonl --out-dir /out --brier-weight 0.25
```

The [stage commands](training/STAGES.md) use per-example weights for supervised training and require newly scored forecasts for the online stage. The full training inputs are still unpublished.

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

We used Lovable to build the trial explorer and checked six sections locally at two screen widths. Four Nebius Token Factory models (muse-spark-open, DeepSeek-V4-Pro-0813, Kimi-K3.1-Pro, GLM-5.4) were among the generators of our SFT rows and preference pairs. We have no verified White Circle reviews for this model's training run. In the training set, 128 written explanations were kept only when an offline White Circle review raised no flag. The 153 code-security reviews belong to an earlier GPT-OSS code model, not this checkpoint.

## Track and release status

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Best-use tracks: lovable, nebius
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: ft-gpt-oss

**Status:** Three-seed held-out clinical evaluation and judge timing runs verified.

## License and scope

Trained weights follow the base model license (`Apache-2.0`). Clinical trial forecasts are for research evaluation only and are not medical advice or a diagnostic tool.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
