#!/bin/bash -l
#SBATCH --job-name=wrist-net
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:18:00
#SBATCH --output=slurm-%j.log
set -euo pipefail
umask 077
export WARP_CACHE_PATH=$HOME/.cache/so101-warp-fresh CUDA_CACHE_PATH=$HOME/.cache/so101-cuda-fresh
revision=${1:?Pass the full Git commit before the trainer arguments}
shift
suite=${1:?Choose vision, recurrent, dense, scaling, camera or native128}
repo=$SLURM_SUBMIT_DIR
run="$repo/outputs/wrist/snellius-$SLURM_JOB_ID"
work=$(mktemp -d "${TMPDIR:-/tmp}/so101-$SLURM_JOB_ID.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
# A queued job must survive a pull in the login checkout. All objects are
# already available in the shared clone, even without internet on the GPU node.
git clone -q --shared --no-checkout "$repo" "$work/code"
cd "$work/code"
git checkout -q --detach "$revision"
test "$(git rev-parse HEAD)" = "$revision"
source snellius/environment.sh
source "$venv/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "Training $revision in $run"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
mkdir "$run"
echo "$revision" > "$run/commit.txt"
cp "$0" "$run/sweep.sh"
common=(--dr 1 --latency true wrist.alignment=true
  wrist.hiwonder.enabled=true
  wrist.bank_size=2048 wrist.seed=21249
  wrist.ppo.epochs=3 wrist.ppo.gamma=0.99
  wrist.ppo.lr=0.00014 wrist.ppo.final_lr=0.00005 wrist.ppo.base_lr_ratio=0.3
  wrist.hiwonder.wood_probability=0.35 wrist.hiwonder.plain_probability=0.28
  wrist.hiwonder.blur_max=0.6 wrist.hiwonder.decoy_probability=0.8
  wrist.hiwonder.raised_probability=0.22 wrist.reward.reach=0.04
  wrist.reward.grip=0.08 wrist.reward.lift=0.18 wrist.reward.success=10
  wrist.reward.table=0.35 wrist.reward.slide_per_m=16 wrist.reward.narrow=0.35
  wrist.reward.table_per_n=0.04)

bench() {
  local id=$1
  shift
  echo "BEGIN $id $(date -Is)"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > "$run/$id.mem" &
  local monitor=$!
  local rc=0
  python -u -m research.train_wrist --run "$run/$id" "${common[@]}" wrist.worlds="$worlds" wrist.ppo.batch="$batch" wrist.hiwonder.samples="$samples" wrist.size="$side" wrist.workspace.min_pixels=$((side*side/256)) wrist.input_mode="$mode" wrist.gru=true wrist.updates=10 "$@" > "$run/$id.log" 2>&1 || rc=$?
  kill "$monitor"
  echo "END $id rc=$rc MiB=$(sort -nr "$run/$id.mem" | sed -n '1p')"
  if ((rc)); then tail -12 "$run/$id.log"; return "$rc"; fi
  grep '^policy_parameters' "$run/$id.log"
  python - "$run/$id/train.jsonl" <<'PY'
import sys,json
rows=list(map(json.loads,open(sys.argv[1])))
a,b=rows[1],rows[-1]
print(round((b["steps"]-a["steps"])/(b["seconds"]-a["seconds"])), "SPS")
PY
}
batch=6144
samples=1
worlds=2048
side=64
mode=area2
# camera CHANNELS [WORLDS] compares the same 128 rays per axis with
# reduction in the renderer or after rollout storage in the policy.
if [[ $suite == camera || $suite == native128 ]]; then
  channels=${2:?Pass the encoder width}
  worlds=${3:-$worlds}
  batch=3072
  if [[ $suite == native128 ]]; then
    side=128
    mode=native
    if bench native-128 wrist.network.channels="$channels"; then exit 0; fi
    # Compare both modes on a smaller rollout only for a confirmed CUDA OOM.
    grep -Ei 'CUDA out of memory|CUDA error 2: out of memory' "$run/native-128.log"
    worlds=1024
    batch=1536
    bench native-128-small wrist.network.channels="$channels"
    mode=area2
    bench area-128-small wrist.network.channels="$channels"
    exit 0
  fi
  bench area-64 wrist.network.channels="$channels"
  mode=native
  bench native-64 wrist.network.channels="$channels"
  samples=2
  bench early-128 wrist.network.channels="$channels"
  samples=1
  side=128
  mode=area2
  bench area-128 wrist.network.channels="$channels"
  exit 0
fi
if [[ $suite == scaling ]]; then
  for worlds in 4096 8192; do
    bench "area2-$worlds" wrist.network.channels=16
  done
  side=32
  mode=native
  bench native-8192 wrist.network.channels=16
  exit 0
fi
bench baseline
case "$suite" in
  dense)
    for shape in 64 128,128 256,256 512,512 256,256,256,256; do
      bench "dense-$shape" "wrist.network.actor=[$shape]" "wrist.network.control=[$shape]" "wrist.network.critic=[$shape]"
    done
    ;;
  recurrent)
    for h in 64 256 512; do bench "gru-$h" wrist.network.hidden="$h"; done
    for layers in 2 3; do bench "layers-$layers" wrist.network.layers="$layers"; done
    bench gru-256x2 wrist.network.hidden=256 wrist.network.layers=2
    ;;
  vision)
    for c in 16 48 64; do bench "channels-$c" wrist.network.channels="$c"; done
    for extra in 1 3; do bench "extra-$extra" wrist.network.extra_convs="$extra"; done
    bench wide-deep wrist.network.channels=64 wrist.network.extra_convs=2
    ;;
  *) echo "Unknown suite $suite" >&2; exit 2 ;;
esac
bench repeat
