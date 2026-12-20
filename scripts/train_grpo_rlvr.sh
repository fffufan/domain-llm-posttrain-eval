#!/usr/bin/env bash
# GRPO + RLVR (Verifiable Rewards) Recipe for Structured Domain Reasoning
# Pre-filtered to keep prompts with baseline pass@8 in [0.125, 0.875] to avoid zero-variance groups.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
SFT_MERGED_MODEL="${SFT_MERGED_MODEL:-output/checkpoints/qwen_domain_sft_merged}"
GRPO_DATASET="${GRPO_DATASET:-output/datasets/grpo_rlvr_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-output/checkpoints/qwen_domain_grpo_lora}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
swift rlhf \
  --rlhf_type grpo \
  --model "${SFT_MERGED_MODEL}" \
  --train_type lora \
  --dataset "${GRPO_DATASET}" \
  --external_plugins src/posttrain_eval/rewards.py \
  --reward_funcs tri_state_acc schema_grounding think_format \
  --reward_weights 1.0 0.5 0.2 \
  --torch_dtype bfloat16 \
  --lora_rank 16 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --num_generations 8 \
  --max_completion_length 2048 \
  --max_length 8192 \
  --temperature 0.9 \
  --top_p 0.95 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --learning_rate 5e-6 \
  --warmup_ratio 0.05 \
  --gradient_checkpointing true \
  --deepspeed configs/ds_zero2.json \
  --eval_steps 50 \
  --save_steps 50 \
  --save_total_limit 2 \
  --logging_steps 5 \
  --log_completions true \
  --output_dir "${OUTPUT_DIR}"
