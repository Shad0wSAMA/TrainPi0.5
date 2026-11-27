#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
policy="${1:-smolvla}"
if [[ $# -gt 0 ]]; then shift; fi
task="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi
case "$policy" in smolvla|act|all) ;; *) echo 'policy must be smolvla, act, or all' >&2; exit 2 ;; esac
case "$task" in bin|box|light|all) ;; *) echo 'task must be bin, box, light, or all' >&2; exit 2 ;; esac
python_cmd="$PWD/.venv/bin/python"
if [[ ! -x "$python_cmd" ]]; then echo 'Run bash setup_h200.sh first.' >&2; exit 1; fi
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$PWD/.cache/torch}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
common=(--steps "${STEPS:-20000}" --batch-size "${BATCH_SIZE:-64}" --workers "${WORKERS:-8}" --save-freq "${SAVE_FREQ:-5000}" --video-backend "${VIDEO_BACKEND:-pyav}")
if [[ "$task" == all ]]; then action=(train-all); else action=(train --task "$task"); fi
policies=("$policy")
if [[ "$policy" == all ]]; then policies=(smolvla act); fi
for selected in "${policies[@]}"; do
  width="${IMAGE_WIDTH:-256}"; height="${IMAGE_HEIGHT:-256}"
  if [[ "$selected" == act ]]; then
    width="${ACT_IMAGE_WIDTH:-$width}"; height="${ACT_IMAGE_HEIGHT:-$height}"
  else
    width="${SMOLVLA_IMAGE_WIDTH:-$width}"; height="${SMOLVLA_IMAGE_HEIGHT:-$height}"
  fi
  "$python_cmd" -m scripts.training "${action[@]}" --policy "$selected" "${common[@]}" --image-width "$width" --image-height "$height" "$@"
done
