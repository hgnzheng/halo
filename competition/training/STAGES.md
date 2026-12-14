# Clinical training stages (`ft-gemma` -> `soup/merged`)

## Prerequisites and dataset setup

Create writable directories and download the clinical training dataset and base weights before launching:

```sh
mkdir -p /model /out /scratch competition/training/data
hf download HargenZ/clinical-forecasting-sft-rl --repo-type dataset --local-dir competition/training/data
hf download google/gemma-4-26B-A4B-it --local-dir /model
```

Set `TRAINING_DATA_DIR=competition/training/data` (all Python runtime helpers are bundled under `competition/training/_vendor/`). Measured training wall time on 8× NVIDIA H100 80GB: `47.62` minutes.

## Training sequence

Base model: Apache-2.0 `google/gemma-4-26B-A4B-it` (January 2025 disclosed pre-training cutoff; subsequent instruction-training cutoff unspecified). The selected release checkpoint `soup/merged` (grid index `6`, weights `[0.4, 0.3, 0.3]` across `sft`, `offline`, and `online1`; 115 target modules updated, all 90 MoE router shards verified bit-identical) is produced by:

```sh
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-gemma sft
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-gemma offline
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma
NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EQ_ALLOCATED=8 PYTHONPATH=.:competition/training torchrun --nnodes=1 --master_addr=127.0.0.1 --master_port=29500 --rdzv_conf=timeout=120 --nproc_per_node=8 competition/training/eq_worker.py train ft-gemma online1
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma
PYTHONPATH=.:competition/training python3 -B competition/training/eq_worker.py export ft-gemma 6
```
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
