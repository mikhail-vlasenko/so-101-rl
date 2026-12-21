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
revision=${1:?Pass the full Git commit before the trainer arguments}
shift
repo=$SLURM_SUBMIT_DIR
run="$repo/outputs/policies/snellius-$SLURM_JOB_ID"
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

# Read older experiment outputs in place. Never mix files from two runs.
job_folder() {
  [[ $1 =~ ^[0-9]+$ ]] || { echo "Expected a numeric job ID" >&2; return 2; }
  local folder="$repo/outputs/policies/snellius-$1"
  if [[ ! -d "$folder" ]]; then
    folder="$repo/outputs/wrist/snellius-$1"
  fi
  for file in config.yaml final.pt; do
    [[ -r "$folder/$file" ]] || { echo "Missing $folder/$file" >&2; return 1; }
  done
  printf '%s\n' "$folder"
}

evaluation=(src.eval --run "$run" --checkpoint final.pt --lift policy)
if [[ ${1:-} == --fresh-cache ]]; then
  # A single diagnostic can recompile without touching other jobs' caches.
  export WARP_CACHE_PATH="$work/warp"
  export CUDA_CACHE_PATH="$work/cuda"
  mkdir -p "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH"
  shift
fi
case ${1:-} in
  --machine-eval)
    [[ $# -ge 5 && $(( ($#-3) % 2 )) == 0 ]] || {
      echo "Expected --machine-eval STAGE SEED JOB CHECKPOINT [JOB CHECKPOINT ...]" >&2
      exit 2
    }
    stage=$2
    seed=$3
    shift 3
    mkdir -p "$repo/outputs/policies"
    mkdir "$run"
    printf '%s\n' "$revision" > "$run/commit.txt"
    while (( $# )); do
      source_run=$(job_folder "$1")
      [[ $2 =~ ^(step[0-9]+|initial|final)\.pt$ ]] || { echo "Invalid checkpoint $2" >&2; exit 2; }
      dest="$run/$1"
      mkdir -p "$dest"
      cp "$source_run"/{config.yaml,train.jsonl,"$2"} "$dest/"
      srun python -u -m src.eval --run "$dest" --checkpoint "$2" \
        "lift.machine.stage=$stage" "lift.eval_seed=$seed"
      shift 2
    done
    exit 0
    ;;
  --drawer-audit|--drawer-solver|--drawer-curve)
    audit=(--initial --seconds 900 --seconds 1800)
    if [[ $1 == --drawer-solver ]]; then
      audit=(--solver-factor 4 --seconds 900)
    elif [[ $1 == --drawer-curve ]]; then
      audit=(--initial --seconds 300 --seconds 600 --seconds 900)
    fi
    seed=${2:?Expected a fresh evaluation seed}
    worlds=${3:?Expected a rollout count}
    shift 3
    sources=()
    for job in "$@"; do
      sources+=("$(job_folder "$job")")
    done
    srun python -u -m research.drawer_audit --out "$run" --seed "$seed" --worlds "$worlds" \
      "${audit[@]}" "${sources[@]}"
    printf '%s\n' "$revision" > "$run/commit.txt"
    exit 0
    ;;
  --transfer-audit)
    [[ $# -ge 4 ]] || { echo "Expected --transfer-audit PARENT_JOB SEED JOB ..." >&2; exit 2; }
    control=$(job_folder "$2")
    seed=$3
    shift 3
    sources=()
    for job in "$@"; do
      sources+=("$(job_folder "$job")")
    done
    srun python -u -m research.transfer_audit --out "$run" --parent "$control" --seed "$seed" "${sources[@]}"
    printf '%s\n' "$revision" > "$run/commit.txt"
    exit 0
    ;;
  --free-exploration|--free-screen)
    # A 50-update screen follows the opening LR schedule of the 9M-step study.
    label=free
    budget=(lift.ppo.final_lr=0.00003 lift.total_steps=9000000)
    if [[ $1 == --free-screen ]]; then
      label=screen
      budget=(lift.ppo.final_lr=0.000059 lift.updates=50)
    fi
    [[ $# == 4 ]] || { echo "Expected $1 PARENT_JOB SEED VARIANT" >&2; exit 2; }
    control=$(job_folder "$2")
    warm="$repo/outputs/discovery/$SLURM_JOB_ID"
    srun python -u -m research.free_exploration --out "$warm" --parent "$control/final.pt" --seed "$3" --variant "$4"
    set -- recipe=drawer_visual "+lift.parent_job=$2" "lift.seed=$3" "lift.run_name=$label-$4" \
      "lift.drawer.experiment=$label-$4" "lift.init_checkpoint=\"$warm/final.pt\"" \
      "lift.init_decoder=\"$warm/segmentation.pt\"" lift.ppo.init_spread_multiplier=1 \
      lift.drawer.curiosity.method=none lift.ppo.lr=0.00008 "${budget[@]}"
    ;;
  --rare-wins)
    [[ $# == 3 ]] || { echo "Expected --rare-wins PARENT_JOB SEED" >&2; exit 2; }
    control=$(job_folder "$2")
    srun python -u -m research.rare_wins --out "$run" --parent "$control/final.pt" --seed "$3"
    printf '%s\n' "$revision" > "$run/commit.txt"
    exit 0
    ;;
  --curious-from|--drawer-visual-from)
    recipe=curious
    if [[ $1 == --drawer-visual-from ]]; then recipe=drawer_visual; fi
    control=$(job_folder "${2:?Expected a lift or drawer job ID}")
    set -- "recipe=$recipe" "+lift.parent_job=$2" "lift.init_checkpoint=\"$control/final.pt\"" "${@:3}"
    ;;
  --machine-from|--single-tray-from|--drawer-from)
    recipe=drawer
    if [[ $1 == --machine-from ]]; then recipe=sponge_machine; fi
    if [[ $1 == --single-tray-from ]]; then recipe=single_tray; fi
    control=$(job_folder "${2:?Expected a lift or drawer job ID}")
    test -r "$control/segmentation.pt" || { echo "Missing $control/segmentation.pt" >&2; exit 1; }
    set -- "recipe=$recipe" "+lift.parent_job=$2" "lift.init_checkpoint=\"$control/final.pt\"" \
      "lift.init_decoder=\"$control/segmentation.pt\"" "${@:3}"
    ;;
  --compare)
    [[ $# == 3 ]] || { echo "Expected --compare SOURCE_JOB REFERENCE_JOB" >&2; exit 2; }
    source_run=$(job_folder "$2")
    control=$(job_folder "$3")
    mkdir -p "$repo/outputs/policies"
    mkdir "$run"
    cp "$source_run"/{config.yaml,initial.pt,final.pt} "$run/"
    printf '%s\n' "$revision" > "$run/commit.txt"
    printf '%s\n' "$2" "$3" > "$run/paired-jobs.txt"
    srun python -u -m src.lift_replay --run "$run" --reference "$control/final.pt"
    echo "Paired evaluation in $run"
    exit 0
    ;;
  --audit)
    evaluation=(src.lift_replay --run "$run")
    shift
    ;;
  --reference-job|--continue-job)
    control=$(job_folder "${2:?Expected a reference job ID}")
    evaluation=(src.lift_replay --run "$run" --reference "$control/final.pt")
    if [[ $1 == --continue-job ]]; then
      test -r "$control/segmentation.pt" || { echo "Missing $control/segmentation.pt" >&2; exit 1; }
      set -- recipe=continue_drive "lift.parent_job=$2" "lift.parent_run=\"$control\"" "${@:3}"
    else
      shift 2
    fi
    ;;
esac
echo "Training $revision in $run"
# Keep the W&B user environment separate from the pinned CUDA packages.
if [[ ${WANDB_MODE:-online} != disabled ]]; then
  logger_python=${WRIST_WANDB_PYTHON:-}
  if [[ -z "$logger_python" && -x "$HOME/.local/bin/wandb" ]]; then
    read -r interpreter < "$HOME/.local/bin/wandb"
    logger_python=${interpreter#\#!}
    # Some H100 nodes cannot mount the older Anaconda prefix in the
    # shebang. Check whether system Python can see the user installation.
    if [[ ! -x "$logger_python" ]] && env -u PYTHONNOUSERSITE /usr/bin/python3 -m wandb --version; then
      logger_python=/usr/bin/python3
    fi
  fi
  if [[ -x "$logger_python" ]]; then
    env -u PYTHONNOUSERSITE "$logger_python" -u -m snellius.log_wandb "$run" \
      --revision "$revision" --done "$work/status" &
    logger_pid=$!
  else
    echo "W&B unavailable. Set WRIST_WANDB_PYTHON to the W&B interpreter." >&2
  fi
fi
srun python -u -m src.train --run "$run" "$@"
printf '%s\n' "$revision" > "$run/commit.txt"
printf '%q ' python -m src.train --run "$run" "$@" > "$run/command.sh"
printf '\n' >> "$run/command.sh"
python -m pip freeze > "$run/packages.txt"
srun python -u -m "${evaluation[@]}"
echo "Results in $run"
