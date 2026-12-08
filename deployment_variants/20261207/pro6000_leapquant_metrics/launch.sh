#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$1
mode=$2
shift 2
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_PLUGINS=""
export FLASHINFER_CUDA_ARCH_LIST=12.0a VLLM_GDN_DECODE_KERNEL=triton VLLM_USE_FLASHINFER_SAMPLER=0

exec 7>>"$base/gpu.lock"
flock -n 7
exec 8>>"$out/owner.lock"
flock -n 8
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --id=0 --query-gpu=name,uuid,compute_cap,driver_version,memory.total,power.limit --format=csv > "$out/gpu.csv"
case "$mode" in
    layer) exec python -B -u "$here/layer_bench.py" "$out/3a" "$@" ;;
    offline) exec python -B -u "$here/offline_suite.py" "$out" --base "$base" "$@" ;;
    capacity) exec python -B -u "$here/resume_kda_capacity.py" "$out" --base "$base" "$@" ;;
    *) printf 'Unknown metric %s\n' "$mode" >&2; exit 2 ;;
esac
