# Clinical training stages (`ft-meta` -> `offline/merged`)

## Prerequisites and dataset setup

Create writable directories and download the clinical training dataset before launching:

```sh
mkdir -p /model /out /scratch competition/training/data
hf download HargenZ/clinical-forecasting-sft-rl --repo-type dataset --local-dir competition/training/data
hf download meta-models/Muse-Glimmer-30B --local-dir /model
```

Set `TRAINING_DATA_DIR=competition/training/data` (all Python runtime helpers are bundled under `competition/training/_vendor/`). Measured training wall time on 8× NVIDIA H100 80GB for the four-step sequence below: `49.98` minutes.

## Training sequence

The selected release checkpoint `offline/merged` (364 target modules updated) is produced by running Stage 1 supervised training, merging the Stage 1 adapter onto the base model, running Stage 2 offline replay on the merged Stage 1 checkpoint, and merging the Stage 2 adapter:

```sh
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-meta sft
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-meta
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-meta offline
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-meta
```

Separate online RL runs (`train ft-meta online1`) logged 2,400 live White Circle reviews across round 1 (1,200 reviews, 27 updates) and round 2 (1,200 reviews, 38 updates; `91/300` argmax counterfactual prompts changed); development selection chose `offline/merged`.
## Environment-variable path overrides

All Python runtime helpers (`phase2_runtime`, `chronos_halo_env`, `dev_s25_soup_selector`, `ek_halo`, and their local support modules) are bundled under `competition/training/_vendor/`. Default container mount paths can be overridden on any host via environment variables:

- `TRAINING_MODEL_DIR` (default `/model`)
- `TRAINING_OUT_DIR` (default `/out`)
- `TRAINING_SCRATCH_DIR` (default `/scratch`)
- `TRAINING_DATA_DIR` (default `competition/training/data`)
- `TRAINING_GROUPS_FILE` (default `/groups.json`)
- `TRAINING_ORIGINAL_DIR` (default `/original`)
- `TRAINING_ADAPTER_DIR` (default `/adapter`)
- `TRAINING_PARENTS_ROOT` (default `/`)
- `TRAINING_METADATA_DIR` (default `/metadata`, used by `encode.py`)
