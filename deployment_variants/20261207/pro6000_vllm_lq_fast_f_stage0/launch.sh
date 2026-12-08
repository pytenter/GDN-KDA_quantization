#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
envdir=${PRO6000_VLLM_ENV:-"$base/env/vllm"}
export PATH="$envdir/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$base/env/cache/vllm"
export TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang"
export TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"
export PYTHONPATH="$here/../pro6000_vllm_lq_fast_f${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$run/qualification" "$run/logs"
exec 7>>"$run/owner.lock"
flock -n 7
exec 8>>"$run/gpu.lock"
flock -n 8

gpu=$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)
test "$gpu" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
if [[ -n $(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader) ]]; then
  echo "GPU already has a compute process" >&2
  exit 1
fi
if [[ $# == 2 ]]; then
  exec python -B -u "$here/paired_refresh.py" "$run" "$2"
fi
rollback="$run/qualification/gdn-rollback"
if [[ ! -s "$rollback.json" || ! -f "$rollback.exit" || $(cat "$rollback.exit") != 0 ]]; then
  rc=0
  python -B -u "$here/../pro6000_vllm_lq/qualify_gdn_verify.py" --model gdn --graph --out "$rollback.json" || rc=$?
  printf '%s\n' "$rc" > "$rollback.exit"
  test "$rc" -eq 0
fi
if [[ ! -s "$run/qualification/stage0-attention.json" ]]; then
  python -B -u "$here/qualify_stage0_attention.py" --out "$run/qualification/stage0-attention.json"
fi
exec python -B -u "$here/paired_stage0.py" "$run" run
