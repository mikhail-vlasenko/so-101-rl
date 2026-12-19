#!/bin/bash -l
set -euo pipefail
source snellius/environment.sh
python3 -m venv "$venv"
source "$venv/bin/activate"
python -m pip install --no-cache-dir torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-cache-dir hydra-core==1.3.2 gymnasium==1.2.3 numpy==2.4.2 \
  opencv-python-headless==4.13.0.92 PyYAML==6.0.3 pillow==12.1.1 absl-py==2.4.0 'etils[epath]==1.13.0'
python -m pip install --no-cache-dir --require-hashes --only-binary=:all: --no-deps -r research/warp-requirements.txt
python -m pip install --no-cache-dir -r research/torchrl-requirements.txt
python -m pip check
