#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Set TRAIN_RUN_TAG to reuse a run's output directories and resume checkpoints.
run_tag="${TRAIN_RUN_TAG:-$(date -u +%Y%m%d_%H%M%S)}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=4
# Default sample mix: 25% clean, 45% noisy, 30% full-state dropout.
# Noise std is measured after state normalization. Dropout applies to augmented samples.
export SMOLVLA_STATE_NOISE_STD="${SMOLVLA_STATE_NOISE_STD:-0.2}"
export SMOLVLA_STATE_CLEAN_PROB="${SMOLVLA_STATE_CLEAN_PROB:-0.25}"
export SMOLVLA_STATE_DROPOUT_PROB="${SMOLVLA_STATE_DROPOUT_PROB:-0.4}"
export SMOLVLA_STATE_LEFT_DROPOUT_PROB="${SMOLVLA_STATE_LEFT_DROPOUT_PROB:-0}"

bash train_h200.sh smolvla all \
  --source ./datasets/data_1202 \
  --output "outputs/smolvla_state_aug_${run_tag}" \
  --steps 20000 \
  --batch-size 32 \
  --workers 10 \
  --accumulation 1 \
  --chunk-size 50 \
  --lr 1e-4 \
  --image-width 256 \
  --image-height 256 \
  --save-freq 5000 \
  --log-freq 20 \
  --eval-freq 1000 \
  --eval-split 0.1 \
  --video-backend pyav \
  --policy.n_action_steps=10 \
  --accelerator.mixed_precision=bf16 \
  --prefetch_factor=2 \
  --dataloader_multiprocessing_context=spawn \
  --max_eval_samples=96 \
  --seed=1126 \
  --env_eval_freq=0 \
  --trackio.enable=false \
  "$@"
