#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
run=$1
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$base/env/cache/vllm"
export TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang"
export TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"

mkdir -p "$run/qualification" "$run/logs"
exec 7>>"$run/owner.lock"
flock -n 7
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --id=0 --query-gpu=name,uuid,compute_cap,driver_version,memory.total,power.limit --format=csv > "$run/gpu.csv"

rollback="$run/qualification/gdn-rollback"
if [[ ! -s "$rollback.json" || ! -f "$rollback.exit" || $(cat "$rollback.exit") != 0 ]]; then
  rc=0
  python -B -u "$here/../pro6000_vllm_lq/qualify_gdn_verify.py" --model gdn --graph --out "$rollback.json" || rc=$?
  printf '%s\n' "$rc" > "$rollback.exit"
  test "$rc" -eq 0
fi
kernel="$run/qualification/target-kernel.json"
current_sha=$(sha256sum "$here/grouped_target.py")
if [[ ! -f "$kernel" ]] || ! grep -Fq "${current_sha%% *}" "$kernel"; then
  python -B -u "$here/qualify_target.py" --out "$kernel" --microbench 20
fi
exec python -B -u "$here/paired_target_split.py" "$run" "${@:2}"
