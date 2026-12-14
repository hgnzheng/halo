# Stage 2 trainer (`ft-inkling`)

This folder holds the second-step trainer for `ft-inkling`. It starts from the step-1 rank-16 supervised adapter (SHA-256 `a1b659389f37`, produced by `competition/training/worker.py`). Stage A runs 6,978 EOS-corrected SFT rows (384 updates), and Stage B runs 1,332 answer-option RL views (91 updates, Brier + 0.20 NLL + 0.15 KL). Training finished in 83.83 minutes on one NVIDIA H200 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, writing adapter SHA-256 `49da105a7130`.

## Download the Stage 2 training splits

Both Stage 2 training splits live in `HargenZ/clinical-forecasting-sft-rl` and match the SHA-256 digests pinned in `competition/training/stage2/train_manifest.json`:

- `data/ft_inkling_stage2_sft_v2_eos.jsonl` (`6,978` rows, SHA-256 `7402c0178ee547dc9031006a4bfc839c6c8443515292ec46a3a1ec8edd8df036`)
- `data/ft_inkling_stage2_rl.jsonl` (`1,332` views, SHA-256 `0b1d53260cea540516aaecbce24bff945f874c348bf502a5902caa4335ccb7b7`)

Stage them in a clean train-only directory containing only `sft_v2_eos.jsonl`, `rl.jsonl`, and `train_manifest.json` (verified by `train_ft_inkling_v2_stage2.py` before training begins):

```sh
mkdir -p stage2_download stage2_data stage2_out
hf download HargenZ/clinical-forecasting-sft-rl \
  data/ft_inkling_stage2_sft_v2_eos.jsonl \
  data/ft_inkling_stage2_rl.jsonl \
  --repo-type dataset --local-dir stage2_download
cp stage2_download/data/ft_inkling_stage2_sft_v2_eos.jsonl stage2_data/sft_v2_eos.jsonl
cp stage2_download/data/ft_inkling_stage2_rl.jsonl stage2_data/rl.jsonl
cp competition/training/stage2/train_manifest.json stage2_data/train_manifest.json
BASE_MODEL="$(hf download thinkingmachines/Inkling-2-Mini-Base --revision b733a3f3232b24bf3f8015d80ca16705d972d40a)"
```

## Run Stage 2 training

Pass `--init-adapter` pointing to the step-1 rank-16 supervised adapter directory (`a1b659389f37`):

```sh
PYTHONPATH=.:competition/training/stage2 python3 -B competition/training/stage2/train_ft_inkling_v2_stage2.py \
  --mode train \
  --base-dir "$BASE_MODEL" \
  --train-dir stage2_data \
  --init-adapter "${INIT_ADAPTER_DIR:?set INIT_ADAPTER_DIR to step-1 adapter directory}" \
  --out-dir stage2_out
```
