#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath "$1")
phase=$2
shift 2
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"
mkdir -p "$out/logs"
exec 7>>"$base/gpu.lock"
flock -n 7
exec 8>>"$out/owner.lock"
flock -n 8
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --id=0 --query-gpu=name,uuid,compute_cap,driver_version,memory.total,power.limit --format=csv > "$out/gpu.csv"

run_case() {
  local script=$1 path=$2
  shift 2
  local log="$out/logs/$(basename "$path")-$stamp.log" rc=0
  printf 'START %s\n' "$path"
  python -B -u "$here/$script.py" --base "$base" --out "$path" "$@" >"$log" 2>&1 || rc=$?
  mkdir -p "$path"
  printf '{"returncode":%s}\n' "$rc" > "$path/exit.json"
  tail -5 "$log"
  return "$rc"
}

stamp=$(date +%s%N)
case "$phase" in
  profiles)
    profiles="$out/profiles/$stamp"
    printf '%s\n' "$profiles"
    for repeat in 1 2; do
      for n in 4096 8192; do
        order=(B F)
        if [[ $((repeat + n / 4096)) -eq 3 ]]; then order=(F B); fi
        for arm in "${order[@]}"; do
          run_case profile_case "$profiles/$n-$arm-r$repeat" --arm "$arm" --length "$n" --repeat "$repeat"
        done
      done
    done
    ;;
  prototype)
    prototype="$out/prototype/$stamp"
    printf '%s\n' "$prototype"
    for batch in 2 64; do
      for n in 4096 8192; do
        run_case prototype_case "$prototype/check-$n-b$batch" --mode check --length "$n" --batch "$batch" --repeat 0
      done
    done
    for n in 4096 8192; do
      run_case prototype_case "$prototype/profile-$n-b64" --mode profile --length "$n" --batch 64 --repeat 1
    done
    ;;
  formal) exec python -B -u "$here/suite.py" "$out/formal" --base "$base" "$@" ;;
  *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
