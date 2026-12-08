#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
phase=$2
shift 2
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"

mkdir -p "$run/logs"
exec 7>>"$base/gpu.lock"
flock -n 7
exec 8>>"$run/owner.lock"
flock -n 8
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --id=0 --query-gpu=name,uuid,compute_cap,driver_version,memory.total,power.limit --format=csv > "$run/gpu.csv"

case "$phase" in
  fixed-round) exec python -B -u "$here/diagnose_round.py" --base "$base" "$@" ;;
  trace-chain) exec python -B -u "$here/trace_chain.py" --base "$base" "$@" ;;
  rollback) exec python -B -u "$here/../pro6000_vllm_lq/qualify_gdn_verify.py" --model kda --graph "$@" ;;
  check-refresh) exec python -B -u "$here/optimized_case.py" --base "$base" "$@" ;;
  check-refresh-control) exec python -B -u "$here/check_refresh_control.py" --base "$base" "$@" ;;
  qualify|formal) exec python -B -u "$here/paired.py" "$run" "$phase" --base "$base" "$@" ;;
  *) printf 'Unknown phase %s\n' "$phase" >&2; exit 2 ;;
esac
