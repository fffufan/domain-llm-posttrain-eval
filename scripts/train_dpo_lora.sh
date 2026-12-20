#!/usr/bin/env bash
# On-Policy Gray-Zone DPO Alignment Recipe (ms-swift + LoRA Reference Sharing)
# NOTE: Using LoRA for DPO shares the frozen 27B/32B base weights between Policy and Reference
# (toggling adapter state instead of loading two full 54GB-65GB copies into VRAM).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
SFT_MERGED_MODEL="${SFT_MERGED_MODEL:-output/checkpoints/qwen_domain_sft_merged}"
DPO_DATASET="${DPO_DATASET:-output/datasets/dpo_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-output/checkpoints/qwen_domain_dpo_lora}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
swift rlhf \
  --rlhf_type dpo \
  --model "${SFT_MERGED_MODEL}" \
  --train_type lora \
  --dataset "${DPO_DATASET}" \
  --split_dataset_ratio 0.05 \
  --torch_dtype bfloat16 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --beta 0.1 \
  --rpo_alpha 0.1 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-6 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.1 \
  --max_length 8192 \
  --gradient_checkpointing true \
  --attn_impl flash_attn \
  --deepspeed configs/ds_zero2.json \
  --eval_steps 25 \
  --save_steps 25 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --output_dir "${OUTPUT_DIR}"
