#!/bin/bash -l
#SBATCH --job-name=so101
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
umask 077
export WARP_CACHE_PATH="$HOME/.cache/so101-warp-fresh"
export CUDA_CACHE_PATH="$HOME/.cache/so101-cuda-fresh"
revision=${1:?Pass the full Git commit before the trainer arguments}
shift
repo=$SLURM_SUBMIT_DIR
run="$repo/outputs/wrist/snellius-$SLURM_JOB_ID"
work=$(mktemp -d "${TMPDIR:-/tmp}/so101-$SLURM_JOB_ID.XXXXXXXX")
logger_pid=
finish_job() {
  local status=$?
  if [[ -n "$logger_pid" ]]; then
    printf '%s\n' "$status" > "$work/status.tmp"
    mv "$work/status.tmp" "$work/status"
    if ! wait "$logger_pid"; then
      echo "W&B logger failed. Training status $status preserved. Backfill from $run." >&2
    fi
  fi
  rm -rf -- "$work"
}
trap finish_job EXIT
# A queued job must survive a pull in the login checkout. All objects are
# already available in the shared clone, even without internet on the GPU node.
git clone -q --shared --no-checkout "$repo" "$work/code"
cd "$work/code"
git checkout -q --detach "$revision"
test "$(git rev-parse HEAD)" = "$revision"
source snellius/environment.sh
source "$venv/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Pass checkpoint IDs as batch arguments. An unset environment variable
# must never silently turn a paired evaluation into a single-policy run.
if [[ ${1:-} == --compare ]]; then
  [[ $# == 3 && $2 =~ ^[0-9]+$ && $3 =~ ^[0-9]+$ ]]
  source_run="$repo/outputs/wrist/snellius-$2"
  control="$repo/outputs/wrist/snellius-$3/final.pt"
  test -r "$control"
  mkdir "$run"
  cp "$source_run"/{config.yaml,initial.pt,final.pt} "$run/"
  printf '%s\n' "$revision" > "$run/commit.txt"
  printf '%s\n' "$2" "$3" > "$run/paired-jobs.txt"
  srun python -u -m research.wrist_replay --run "$run" --reference "$control"
  echo "Paired evaluation in $run"
  exit 0
fi
echo "Training $revision in $run"
reference=()
if [[ ${1:-} == --reference-job ]]; then
  [[ $2 =~ ^[0-9]+$ ]]
  reference=(--reference "$repo/outputs/wrist/snellius-$2/final.pt")
  shift 2
fi
# Keep the W&B user environment separate from the pinned CUDA packages.
if [[ ${WANDB_MODE:-online} != disabled ]]; then
  logger_python=${WRIST_WANDB_PYTHON:-}
  if [[ -z "$logger_python" && -x "$HOME/.local/bin/wandb" ]]; then
    read -r interpreter < "$HOME/.local/bin/wandb"
    logger_python=${interpreter#\#!}
  fi
  if [[ -x "$logger_python" ]]; then
    env -u PYTHONNOUSERSITE "$logger_python" -u snellius/wrist_wandb.py "$run" \
      --revision "$revision" --done "$work/status" &
    logger_pid=$!
  else
    echo "W&B unavailable. Set WRIST_WANDB_PYTHON to the W&B interpreter." >&2
  fi
fi
srun python -u -m research.train_wrist --run "$run" "$@"
printf '%s\n' "$revision" > "$run/commit.txt"
printf '%q ' python -m research.train_wrist --run "$run" "$@" > "$run/command.sh"
printf '\n' >> "$run/command.sh"
python -m pip freeze > "$run/packages.txt"
srun python -u -m research.wrist_replay --run "$run" "${reference[@]}"
echo "Results in $run"
