#!/bin/bash
# Run in the dedicated Snellius clone, from the repository root.
set -euo pipefail
git pull --ff-only
revision=$(git rev-parse HEAD)
echo "Submitting $revision"
sbatch snellius/train.sbatch "$revision" "$@"
