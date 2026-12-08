#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"
mkdir -p "$run/logs"
exec 7>>"$run/owner.lock"
flock -n 7
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --id=0 --query-gpu=name,uuid,compute_cap,driver_version,power.limit --format=csv > "$run/gpu.csv"

point() {
    local label=$1
    shift
    echo "START $label"
    local rc=0
    python -B -u "$here/replay.py" "$@" --out "$run/$label" >"$run/logs/$label.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" >"$run/logs/$label.exit"
    test "$rc" = 0 || return "$rc"
    echo "DONE $label"
}

point natural-fp generate --target fp
ref="$run/natural-fp/reference.json"
point fp-fp replay --target fp --reference "$ref"
point lq-lq replay --target lq --reference "$ref"
point fp-lq replay --target fp --reference "$ref" --draft-tape "$run/lq-lq/acceptance.jsonl"
point lq-fp replay --target lq --reference "$ref" --draft-tape "$run/fp-fp/acceptance.jsonl"
python -B "$here/aggregate.py" "$run"/{fp-fp,lq-lq,fp-lq,lq-fp}/acceptance.jsonl \
    --out "$run/summary.json" --strict
