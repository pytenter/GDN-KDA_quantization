#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$1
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

stamp=$(date +%s%N)
run_case() {
  local script=$1 path=$2
  shift 2
  local log="$out/logs/$phase-$(basename "$path")-$stamp.log" rc=0
  printf 'START %s\n' "$path"
  python -B -u "$here/$script.py" --base "$base" --out "$path" "$@" >"$log" 2>&1 || rc=$?
  mkdir -p "$path"
  printf '{"returncode":%s}\n' "$rc" > "$path/exit.json"
  tail -8 "$log"
  return "$rc"
}

case "$phase" in
  fixture)
    exec python -B -u "$here/check_rank.py" --out "$out/qualification/rank-$stamp.json"
    ;;
  qualification)
    for batch in 2 64; do
      for n in 4096 8192; do
        for arm in batched serial; do
          run_case batch_case "$out/qualification/$stamp/$n-b$batch-$arm" --arm "$arm" \
            --mode check --length "$n" --batch "$batch" --repeat 0
        done
      done
    done
    ;;
  shadow)
    for n in 4096 8192; do
      run_case shadow_replay "$out/shadow/$stamp/$n" --length "$n"
    done
    ;;
  profiles)
    for n in 4096 8192; do
      for arm in serial batched; do
        run_case batch_case "$out/profiles/$stamp/$n-$arm" --arm "$arm" \
          --mode profile --length "$n" --batch 64 --repeat 1
      done
    done
    exec python -B "$here/refresh_suite.py" "$out" profiles --profiles "$out/profiles/$stamp"
    ;;
  formal) exec python -B -u "$here/refresh_suite.py" "$out/formal" formal --base "$base" "$@" ;;
  *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
