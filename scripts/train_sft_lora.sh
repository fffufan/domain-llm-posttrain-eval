#!/usr/bin/env bash
# 27B / 32B Domain LoRA SFT Recipe (ms-swift + DeepSpeed ZeRO-2, 2x 80GB A800/H800)
# Mixes filtered domain and general instruction datasets at an 80/20 sample-count ratio.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3-32B}"
TRAIN_DATASET="${TRAIN_DATASET:-output/datasets/sft_train.jsonl}"
GENERAL_DATASET="${GENERAL_DATASET:-output/datasets/general_instructions.jsonl}"
DOMAIN_SAMPLE_COUNT="${DOMAIN_SAMPLE_COUNT:-$(wc -l < "${TRAIN_DATASET}")}"
read -r DOMAIN_SAMPLE_COUNT GENERAL_SAMPLE_COUNT < <(python -c 'from posttrain_eval.formatters import dataset_mixture_sample_counts; import sys; print(*dataset_mixture_sample_counts(int(sys.argv[1])))' "${DOMAIN_SAMPLE_COUNT}")
VAL_DATASET="${VAL_DATASET:-output/datasets/sft_val.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-output/checkpoints/qwen_domain_sft_lora}"

NPROC_PER_NODE="${NPROC_PER_NODE}" \
swift sft \
  --model "${MODEL_ID}" \
  --train_type lora \
  --dataset "${TRAIN_DATASET}#${DOMAIN_SAMPLE_COUNT}" "${GENERAL_DATASET}#${GENERAL_SAMPLE_COUNT}" \
  --val_dataset "${VAL_DATASET}" \
  --torch_dtype bfloat16 \
  --lora_rank 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --target_modules all-linear \
  --num_train_epochs 2 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --max_length 8192 \
  --gradient_checkpointing true \
  --attn_impl flash_attn \
  --packing true \
  --loss_scale default \
  --deepspeed configs/ds_zero2.json \
  --eval_steps 50 \
  --save_steps 50 \
  --save_total_limit 3 \
  --logging_steps 5 \
  --dataloader_num_workers 4 \
  --dataset_num_proc 4 \
  --output_dir "${OUTPUT_DIR}"
