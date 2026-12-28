#!/bin/bash
# Provision the pinned Python 3.12 MuJoCo Warp + TorchRL virtualenv on a Colab VM.
# Keeps the same package pins as snellius/setup.sh and requirements/{warp,torchrl}.txt.
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
venv="${SO101_COLAB_VENV:-/content/.venvs/so101-wrist-42}"
stamp_file="$venv/.so101-env-hash"

env_hash=$(
  cat \
    "$repo_root/colab/setup.sh" \
    "$repo_root/requirements/warp.txt" \
    "$repo_root/requirements/torchrl.txt" \
    | sha256sum | awk '{print $1}'
)

if [[ -x "$venv/bin/python" && -f "$stamp_file" && "$(cat "$stamp_file")" == "$env_hash" ]]; then
  echo "[so101-colab] Reusing existing venv at $venv"
  exit 0
fi

echo "[so101-colab] Creating Python 3.12 venv at $venv"
rm -rf "$venv"
uv venv --python 3.12 --seed "$venv"

uv pip install --python "$venv/bin/python" --no-cache \
  torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128

uv pip install --python "$venv/bin/python" --no-cache \
  hydra-core==1.3.2 gymnasium==1.2.3 numpy==2.4.2 \
  opencv-python-headless==4.13.0.92 PyYAML==6.0.3 pillow==12.1.1 \
  absl-py==2.4.0 'etils[epath]==1.13.0' transformers==4.51.3 scipy==1.18.1 wandb

"$venv/bin/python" -m pip install --no-cache-dir --require-hashes --only-binary=:all: --no-deps \
  -r "$repo_root/requirements/warp.txt"

uv pip install --python "$venv/bin/python" --no-cache \
  -r "$repo_root/requirements/torchrl.txt"

"$venv/bin/python" -m pip check
printf '%s\n' "$env_hash" > "$stamp_file"
echo "[so101-colab] Environment ready at $venv"
