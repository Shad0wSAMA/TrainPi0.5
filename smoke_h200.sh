#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source "$PWD/setup_h200.sh" --activate-only
stamp="$(date -u +%Y%m%d_%H%M%S)"
for policy in smolvla act; do
  venv/bin/python -m scripts.training train-all --policy "$policy" --steps 4 --batch-size 2 --workers 0 --eval-freq 4 --log-freq 1 --save-freq 0 --output "outputs/smoke_${stamp}/$policy"
  venv/bin/python -m scripts.training train --policy "$policy" --resume "outputs/smoke_${stamp}/$policy/bin" --steps 8 --save-freq 0 --eval_steps=0
  venv/bin/python -m scripts.check_resolution --checkpoint "outputs/smoke_${stamp}/$policy/bin/checkpoints/000008/pretrained_model"
  venv/bin/python -m scripts.evaluate --checkpoint "outputs/smoke_${stamp}/$policy/bin/checkpoints/000008/pretrained_model" --samples 4
done
echo "Eight-model GPU train/eval/save smoke and two resume/inference checks passed: outputs/smoke_$stamp"
