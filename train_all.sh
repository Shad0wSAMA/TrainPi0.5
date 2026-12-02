#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export TRAIN_RUN_TAG="${TRAIN_RUN_TAG:-$(date -u +%Y%m%d_%H%M%S)}"
bash train_smolvla.sh "$@"
bash train_act.sh "$@"
