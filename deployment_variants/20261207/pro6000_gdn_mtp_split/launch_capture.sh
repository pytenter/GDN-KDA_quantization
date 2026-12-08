#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
prior=$2
shift 2
strategies=("$@")
if [[ ${#strategies[@]} -eq 0 ]]; then
    strategies=(B F)
fi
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
for strategy in "${strategies[@]}"; do
    for target in fp lq; do
        label="$strategy-$target-capture"
        if [[ -f "$run/$label/capture-proof.json" && -f "$run/logs/$label.exit" ]] &&
           [[ $(cat "$run/logs/$label.exit") = 0 ]]; then
            printf 'RESUME %s\n' "$label"
            continue
        fi
        printf 'START %s\n' "$label"
        rc=0
        python -B -u "$here/runner.py" capture --strategy "$strategy" --target "$target" \
            --reference "$prior/natural-fp/reference.json" --allowlist "$prior/fp-fp/acceptance.jsonl" \
            --out "$run/$label" >"$run/logs/$label.log" 2>&1 || rc=$?
        printf '%s\n' "$rc" >"$run/logs/$label.exit"
        test "$rc" = 0 || exit "$rc"
        printf 'DONE %s\n' "$label"
    done
done
