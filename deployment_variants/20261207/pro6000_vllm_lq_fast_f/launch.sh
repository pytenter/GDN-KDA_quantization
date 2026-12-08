#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
phase=$2
shift 2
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

mkdir -p "$run/qualification" "$run/logs"
exec 7>>"$run/owner.lock"
flock -n 7

if [[ "$phase" == rollback ]]; then
  exec 8>>"$run/gpu.lock"
  flock -n 8
  for model in gdn kda; do
    evidence="$run/qualification/$model-rollback"
    if [[ -s "$evidence.json" && -f "$evidence.exit" && $(cat "$evidence.exit") == 0 ]]; then
      continue
    fi
    rc=0
    python -B -u "$here/../pro6000_vllm_lq/qualify_gdn_verify.py" \
      --model "$model" --graph --out "$evidence.json" || rc=$?
    printf '%s\n' "$rc" > "$evidence.exit"
    test "$rc" -eq 0
  done
elif [[ "$phase" == kernel ]]; then
  exec 8>>"$run/gpu.lock"
  flock -n 8
  export PYTHONPATH="$here/../pro6000_vllm_lq${PYTHONPATH:+:$PYTHONPATH}"
  python -B -u "$here/qualify_grouped_draft_attention.py" "$@"
elif [[ "$phase" == indices ]]; then
  exec 8>>"$run/gpu.lock"
  flock -n 8
  python -B -u "$here/qualify_fast_indices.py" --out "$run/qualification/fast-indices.json"
elif [[ "$phase" == eager-check ]]; then
  exec 8>>"$run/gpu.lock"
  flock -n 8
  python -B -u "$here/qualify_draft_graph_eager.py" "$@"
else
  python -B -u "$here/suite.py" "$run" "$phase" "$@"
fi
