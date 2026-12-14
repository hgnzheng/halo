# ft-inkling · Inkling 2 Mini clinical trial forecasts, trained on one H200

**Team lead:** @hgnzheng

Each question gives a clinical trial's registered protocol and asks whether the trial met its primary endpoint. `Inkling-2-Mini-Base` is a pretrained model with no chat tuning. Before fine-tuning its accuracy is 47.61% on 773 questions from 274 trials with 2026 outcome dates, and 25.25% (101 of 400) on a general-skills set.

We trained a rank-16 LoRA adapter (59.85 MB, SHA-256 `49da105a7130`) on one NVIDIA H200 on Hugging Face Jobs in 83.83 minutes. Stage A is supervised fine-tuning on 6,978 rows (384 updates). Stage B trains the answer probabilities on 1,332 offline reinforcement-learning views (91 updates), with a Brier-score loss plus 0.20 negative log-likelihood and 0.15 KL divergence from the Stage A model. This run started from an earlier rank-16 supervised adapter of ours (SHA-256 `a1b659389f37`, 3,478 rows, 435 steps, about 90 minutes including evaluation), which is not counted in the 83.83 minutes or row counts.

Results are means of three evaluation seeds.

- **2026 questions.** Accuracy rose from 47.61% to 69.43% (+21.82 points; +20.96, +19.79 and +24.71 by seed).
- **Development 2025.** On 808 yes/no questions from 227 trials, AUROC with each trial weighted equally rose from 0.5003 to 0.6692.
- **General skills.** Accuracy rose from 25.25% to 51.50% (206 of 400 on every seed): GSM8K 81.0%, MMLU-Pro 52.1%, IFEval 43.8%, BFCL 21.3%.
- **Evaluation time.** Each fine-tuned seed took 995.8 to 1,006.8 s after 330 to 339 s of setup, against a 7,100 s limit.

## Limits

- **Overconfident probabilities.** On yes/no questions the adapter's log loss is 0.78 to 1.16; a constant 50% forecast scores 0.69. Its Brier score exceeds that forecast's 0.25 on Summer 2026 (0.271) and Development 2025 (0.280).
- **Newest questions.** On the 34 questions with the latest outcome dates, accuracy rose only from 57.84% to 59.80%, and the Brier score worsened from 0.269 to 0.329.
- **Three-option questions.** On 35 Summer 2026 questions, accuracy is 79.05% but macro-F1, which weights the three answers equally, is 29.42%.

![Three-split trial-weighted AUROC for base model vs adapter: Development 2025 0.5003 to 0.6692, Summer 2026 0.5168 to 0.6566, and Fall 2026 0.4620 to 0.6559](figures/fig_v45_ft_inkling.svg)

*Live three-seed H200 trial-weighted AUROC on Development 2025 (808 questions, 227 trials), Summer 2026 (268 questions, 103 trials), and Fall 2026 (436 questions, 141 trials). The 34-question Live 2026 split appears in the table below. This run used no live White Circle reviews.*

## 2026 held-out clinical results

| 2026 split | Questions (trials) | Accuracy (base model → adapter) | Macro-F1 | Trial AUROC | Endpoint Brier |
|---|---:|---|---|---|---|
| Summer 2026 binary | 268 (103) | 50.00% → 66.92% | 49.87% → 66.67% | 0.5168 → 0.6566 | 0.4153 → 0.2708 |
| Summer 2026 three-option | 35 (12) | 35.24% → 79.05% | 17.22% → 29.42% | – | 1.0347 → 0.3523 |
| Fall 2026 binary | 436 (141) | 46.33% → 70.95% | 43.15% → 63.60% | 0.4620 → 0.6559 | 0.3929 → 0.2193 |
| Live 2026 binary | 34 (34) | 57.84% → 59.80% | 57.61% → 59.61% | 0.5984 → 0.6389 | 0.2688 → 0.3294 |
| **Pooled 2026 held-out** | **773 (274)** | **47.61% → 69.43%** | – | – | – |

Each live H200 seed scored all 773 held-out 2026 clinical questions across 274 distinct trials (the shared roster across all five clinical tracks). Three-seed pooled accuracy rose from 47.61% to 69.43% (+21.82 points; per-seed gains +20.96, +19.79, and +24.71 points). Summer binary gained +16.92 points in accuracy and +13.97 points in trial AUROC, and Summer three-option gained +43.81 points while cutting Brier loss from 1.0347 to 0.3523. Fall binary gained +24.62 points in accuracy and +19.39 points in trial AUROC. Including the single excluded Summer endpoint (269 binary questions, 774 total) gives 49.94% → 67.04% Summer binary accuracy (AUROC 0.5154 → 0.6571, Brier 0.4159 → 0.2698) and 47.59% → 69.47% pooled accuracy (+21.88 points). On the small 34-question Live 2026 split, accuracy rose from 57.84% to 59.80% and trial AUROC rose from 0.5984 to 0.6389.

## Live H200 judge timing certification

We evaluated the packaged judge (`competition/scoring.py` and `competition/inkling_judge_eval.py`, with `competition/protocol.json` unchanged at SHA-256 `df1bcdd5641f`) on one NVIDIA H200 across all 2,031 requests per seed. Two evaluator fixes removed a two-hour timeout while leaving `competition/protocol.json` unchanged. The judge caches vocabulary size once per panel instead of once per token, and keeps grouped expert matrix multiplications across larger H200 batches (100 GSM8K, 80 IFEval, 56 and 24 BFCL rows).

| Role and seed | Setup (s) | Evaluation (s) | Total (min) | Cap ÷ evaluation time | Dev AUROC | General accuracy (400) |
|---|---:|---:|---:|---:|---:|---:|
| Base model, seed 42 | 213.7 | 923.9 | 19.0 | 7.7× | 0.4672 | 25.25% (101/400) |
| Base model, seed 123 | 205.4 | 810.2 | 16.9 | 8.8× | 0.5101 | 25.25% (101/400) |
| Base model, seed 2026 | 192.9 | 807.0 | 16.7 | 8.8× | 0.5236 | 25.25% (101/400) |
| Adapter, seed 42 | 339.5 | 995.8 | 22.3 | 7.1× | 0.6958 | 51.50% (206/400) |
| Adapter, seed 123 | 330.1 | 1,004.0 | 22.2 | 7.1× | 0.6579 | 51.50% (206/400) |
| Adapter, seed 2026 | 335.1 | 1,006.8 | 22.4 | 7.1× | 0.6539 | 51.50% (206/400) |

Across all three matched seeds on one H200, live evaluation averaged 0.5003 development AUROC for the base model and 0.6692 for the adapter (+16.89 points; per-seed gains +22.86, +14.78, and +13.03 points). Every base-model seed answered 101/400 general questions correctly (25.25%) and every adapter seed answered 206/400 (51.50%, +26.25 points vs base model: GSM8K 15.00% to 81.00%, MMLU-Pro 47.14% to 52.14%, IFEval 22.50% to 43.75%, BFCL 2.50% to 21.25%). Base-model runs on Modal used 11.4–13.0% of the 7,100-second post-setup cap (16.7–19.0 minutes total), and adapter runs on Hugging Face Jobs used 14.0–14.2% (22.2–22.4 minutes total).

Open items: Public weights and training data remain unverified. Hardware reproduction requires an independent rerun. The submitted adapter continues from an earlier rank-16 supervised adapter (SHA-256 a1b659389f37, 3,478 rows, 435 steps, about 90 minutes on one H200 including evaluation). The listed run.minutes (83.83) covers only the second training step, run by competition/training/stage2/train_ft_inkling_v2_stage2.py.

## Evaluation protocol

Each question gives a trial protocol and asks whether the trial met its primary endpoint. The primary held-out headline pools 773 questions across 274 trials in the 2026 panels (matching the other four clinical tracks). The secondary selection metric is trial-weighted AUROC on 808 binary Development 2025 questions from 227 trials: how often a met endpoint ranks above a missed one, with half credit for ties. Another 400 questions test general retention.

## Audit and reproducibility notes

| Model or panel | Verified release, cutoff, or outcome-date window |
|---|---|
| Base model (`thinkingmachines/Inkling-2-Mini-Base`) | 2026-12-11 release; exact training cutoff not disclosed in the model card (base model scored near chance at 47.61% pooled 2026 accuracy and 0.5003 Dev AUROC) |
| Summer 2026 held-out (303 questions, 107 trials) | Earliest evidence date 2026-06-02; latest 2026-09-16 (300/303 dated, 3 missing) |
| Fall 2026 held-out (436 questions, 141 trials) | Earliest registry `results_first_post_date` 2026-09-01; latest 2026-11-30 (436/436 dated) |
| Live 2026 held-out (34 questions, 34 trials) | Earliest registry `results_first_post_date` 2026-11-16; latest 2026-12-08 (34/34 dated) |

- **Fall 2026 labels.** All 436/436 Fall endpoints have registry posting dates (2026-09-01 to 2026-11-30) and were set by a two-of-three majority vote that included GPT-5.2; per-voter tallies were not kept. Across our 38-model evaluation matrix, the top two Fall models (Muse-Spark-Open and Muse-Spark-1.3) are non-GPT models.
- **Fresh trials and fixed seeds.** `judge.py` scores the frozen 773-question panel. To score new trials, rebuild the prompt panel with `competition/inkling_judge_eval.py` (`clinical_prompt`); the counts checked in `scoring.py` change with the panel. Fixed seeds (`42, 123, 2026`) select pre-built per-seed option orderings.
- **General-skills templates and cap.** `competition/judge.py` sends identical prompt templates and decoding limits from `tokens.json.gz` to base and fine-tuned models (960-token cap on GSM8K and BFCL; length truncation scores empty). Base-model (`25.25%`, 101/400) general retention reflects evaluating a pretrained base model (`Inkling-2-Mini-Base`), not an instruction-tuned chat model. Two-stage LoRA post-training raised general retention to `51.50%` (`206/400` on all three seeds, rising on all four tasks: GSM8K `15.00%` to `81.00%`, MMLU-Pro `47.14%` to `52.14%`, IFEval `22.50%` to `43.75%`, BFCL `2.50%` to `21.25%`).
- **Train–test overlap audit.** Full-corpus hashing across 33,233 training rows and 1,630 evaluation rows (0% truncated) found 0 exact prompt overlaps, 0 protocol-body overlaps, 0 NCT ID overlaps, and 0 alias-group overlaps (max 8-shingle Jaccard 0.1871).

## Decoding settings

The judge checks the token archive's checksum and request count. On the native Halo path it prepares the inputs from the packaged panels and uses the same decoding procedure for both roles. The fine-tuned role loads the adapter onto the base model.

| Requests per seed | Tasks | `temperature` | `top_p` | `max_tokens` | Scored from |
|---:|---|---:|---:|---:|---|
| 1,771 | clinical (1,631), MMLU-Pro (140) | 1.0 | 1.0 | 1 | answer-letter log-probabilities |
| 180 | GSM8K (100), BFCL (80) | 0.0 | 1.0 | 512 | generated text |
| 80 | IFEval (80) | 0.0 | 1.0 | 2,048 | generated text |

Clinical and multiple-choice scoring uses the next answer-token scores. For generated answers, any reasoning text counts toward the task's output limit.

## Running one seed

Allowed seeds: `42`, `123`, or `2026`. Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. On a fresh node with an empty Hugging Face cache, download both the pinned base revision and the adapter first. Then run once per role (`ROLE=base MODEL="$BASE_MODEL"`, or `ROLE=finetuned MODEL=adapter`) for each seed in 42, 123, 2026 (2,031 requests per seed).

```sh
BASE_MODEL="$(hf download thinkingmachines/Inkling-2-Mini-Base --revision b733a3f3232b24bf3f8015d80ca16705d972d40a)"
hf download HargenZ/ft-inkling --local-dir adapter
INKLING_BACKEND=halo VLLM_SERVER_URL= BASE_MODEL="$BASE_MODEL" python3 -B competition/judge.py --config competition/recipe.yaml --model "${MODEL:-adapter}" --role "${ROLE:-finetuned}" --seed "${SEED:?set SEED to 42, 123 or 2026}" --out "${OUT:-results}"
```

Use native Halo on one H200. For the base role, set MODEL to the local packed three-pass base model. For the finetuned role, set BASE_MODEL to that base model and MODEL to the local adapter. The command disables server routing. Each seed covers 1,631 clinical and 400 general questions.

The evaluator times setup separately. It stops a seed at 7,100 seconds after setup and saves a timing report on success.

## Training

Training runs our Halo fork (Halo at `12fac07e1422` plus this branch's `competition/` folder) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The entry point `competition/training/worker.py` builds on `halo.model_loading`, `halo.models`. First stage:

```sh
mkdir -p /exchange &&
BOOT_SHA=$(git rev-parse HEAD) PYTHONPATH=.:competition/training REMOTE_RUN=1 python3 -B competition/training/worker.py
```

Run from the repository root on one H200. Unpack the training archive into a writable directory, set TRAIN_WORKDIR to that directory and set BOOT_SHA to the archive’s SHA-256 digest. The worker defaults to `competition/training`. The unpacked scripts must match this checkout. Mount a writable `/exchange` for outputs and the base-model checkpoint at `/base` for offline use. The packer reads archived sources under TRAINING_SOURCES and scan rules under REVIEW_TOOLS_ROOT. The public training export remains outstanding.

The command above ran step 1 on one H200 in Hugging Face Jobs (3,478 rows, 435 steps, about 90 minutes including evaluation) to produce the starting rank-16 adapter (SHA-256 `a1b659389f37`). Step 2 continued from that checkpoint using `competition/training/stage2/train_ft_inkling_v2_stage2.py` (bundled with `stage2_core.py`, `train_manifest.json`, and `README.md`). That second trainer ran 6,978 EOS-corrected supervised rows in Stage A (384 updates) and 1,332 answer-option views in Stage B (91 updates, Brier + 0.20 NLL + 0.15 KL) in 83.83 minutes, writing `49da105a7130`. Download both Stage 2 files from `HargenZ/clinical-forecasting-sft-rl` via `hf download HargenZ/clinical-forecasting-sft-rl data/ft_inkling_stage2_sft_v2_eos.jsonl data/ft_inkling_stage2_rl.jsonl --repo-type dataset` (exact setup commands in `competition/training/stage2/README.md`).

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

We used Lovable to build the trial explorer and checked six sections at 360 and 1,360 px. On Modal (1x NVIDIA H200 141GB), we ran opt-inkling benchmarking and three ft-inkling base H200 judge timing runs (807.0 to 923.9 s eval; base runs about 0.9 hours). On Hugging Face Jobs (1x NVIDIA H200 141GB), we ran ft-inkling Stage A+B LoRA training (83.83 min) and three matched adapter H200 judge timing runs (995.8 to 1,006.8 s eval, about 2.5 hours total). Four Nebius Token Factory models (muse-spark-open, DeepSeek-V4-Pro-0813, Kimi-K3.1-Pro, GLM-5.4) were among the generators of our SFT rows and preference pairs. We have no verified White Circle reviews for this model's training run.

## Track and release status

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini-Base
- Best-use tracks: lovable, modal, nebius
- Team lead: @hgnzheng
- Branch of the public fork that holds the final code: ft-inkling

**Status:** Three-seed held-out clinical evaluation and judge timing runs verified.

## License and scope

Trained weights follow the base model license (`Apache-2.0`). Clinical trial forecasts are for research evaluation only and are not medical advice or a diagnostic tool.

## Acknowledgment

- Rules read and accepted by: @hgnzheng, 2026-12-13
