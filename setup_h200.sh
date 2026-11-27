#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$PWD/.cache/torch}"
export HF_HUB_DISABLE_TELEMETRY=1
LEROBOT_COMMIT=8d1745b827e17ffd8cdd258b0f7ff62a41ed86f4
if ! command -v nvidia-smi >/dev/null; then
  echo 'NVIDIA driver / nvidia-smi is required.' >&2
  exit 1
fi
nvidia-smi
if command -v uv >/dev/null; then
  uv_cmd=(uv)
else
  python3 -m venv .bootstrap
  .bootstrap/bin/python -m pip install 'uv==0.13.10'
  uv_cmd=(.bootstrap/bin/uv)
fi
"${uv_cmd[@]}" python install 3.12
if [[ ! -x .venv/bin/python ]]; then
  "${uv_cmd[@]}" venv --python 3.12 --seed .venv
fi
if [[ ! -d lerobot ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Shad0wSAMA/lerobot.git lerobot
  GIT_LFS_SKIP_SMUDGE=1 git -C lerobot checkout "$LEROBOT_COMMIT"
else
  actual_commit="$(git -C lerobot rev-parse HEAD)"
  if [[ "$actual_commit" != "$LEROBOT_COMMIT" ]]; then
    echo "Existing lerobot checkout is $actual_commit; expected $LEROBOT_COMMIT. It was not modified." >&2
    exit 1
  fi
fi
"${uv_cmd[@]}" pip install --python .venv/bin/python 'torch==2.10.0' 'torchvision==0.25.0' --index-url https://download.pytorch.org/whl/cu128
"${uv_cmd[@]}" pip install --python .venv/bin/python 'torchcodec==0.10.0' --index-url https://download.pytorch.org/whl/cpu --no-deps
"${uv_cmd[@]}" pip install --python .venv/bin/python -r requirements-h200.txt
.venv/bin/python -m pip check
.venv/bin/python -m scripts.training doctor
.venv/bin/python -m scripts.training download
.venv/bin/python -m scripts.training download-act
.venv/bin/python -m pip freeze > requirements-h200-installed.txt
echo 'Environment ready. Place the three datasets in datasets/data_1126/, then run:'
echo '.venv/bin/python -m scripts.training audit'
echo '.venv/bin/python -m scripts.training prepare'
echo 'bash train_h200.sh smolvla all'
