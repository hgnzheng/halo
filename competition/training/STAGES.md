# Clinical training stage (`ft-gpt-oss` -> `s25/merged`)

## Prerequisites and dataset setup

```sh
mkdir -p /base /out /scratch competition/training/data
hf download HargenZ/clinical-forecasting-sft-rl data/ft_gpt_oss_stage25_train.tokenized.jsonl --repo-type dataset --local-dir competition/training/data
cp competition/training/data/data/ft_gpt_oss_stage25_train.tokenized.jsonl competition/training/data/train.tokenized.jsonl
hf download openai/gpt-oss-20b --local-dir /base
```

The tokenized training split (`2,560` rows, SHA-256 `5bdc2419af3f358a72bbe1f2014ccd0df0cc4901f40015d30f588bf56adc6bca`) and dataset-generation scripts (`code/stage25_direct_option_polish.py`, `code/encode.py`) live in `HargenZ/clinical-forecasting-sft-rl`.

Measured training wall time on 8× NVIDIA H100 80GB: `7.25` minutes (80 global steps, rank-8 LoRA on attention projections, cross-entropy + 0.25 × Brier over legal option letters, 48 expert router tensors verified byte-identical after merge). Training recipe: `competition/training/s25_train.yaml`.

## Training command

```sh
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=.:competition/training torchrun --nnodes=1 --node_rank=0 --master_addr=127.0.0.1 --master_port=29553 --nproc_per_node=8 competition/training/stage25_direct_option_polish.py --worker-train --track ft-gpt-oss --lora-scope standard --train-yaml competition/training/s25_train.yaml --dataset competition/training/data/train.tokenized.jsonl --out-dir /out --brier-weight 0.25
```
## Environment-variable path overrides

All Python runtime helpers (`phase2_runtime`, `chronos_halo_env`, `statistical_ledger_validator`, and track-specific inference/merge modules) are bundled under `competition/training/_vendor/`. Default container mount paths can be overridden via environment variables:

- `TRAINING_BASE_DIR` (default `/base`)
- `TRAINING_SCRATCH_DIR` (default `/scratch`)
- `TRAINING_CHECKED_DIR` (default `/checked`)
- `TRAINING_KIT_DIR` (default `competition/training`)
- `TRAINING_DATA_DIR` (default `competition/training/data`)
