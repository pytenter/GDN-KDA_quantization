#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=$1
reference=$2
shift 2
base=${PRO6000_ASSETS:-/srv/pro6000-assets}
export PRO6000_ASSETS="$base"
export PATH="$base/env/vllm/bin:/usr/local/cuda-12.8/bin:/usr/bin:/bin"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VLLM_CACHE_ROOT="$base/env/cache/vllm" TRITON_CACHE_DIR="$base/env/cache/triton"
export TILELANG_CACHE_DIR="$base/env/cache/tilelang" TORCHINDUCTOR_CACHE_DIR="$base/env/cache/torchinductor"

exec 7>>"$base/gpu.lock"
flock -n 7
exec 8>>"$out/owner.lock"
flock -n 8
test "$(nvidia-smi --id=0 --query-gpu=uuid --format=csv,noheader)" = "${PRO6000_GPU_UUID:?Set PRO6000_GPU_UUID to the test card UUID}"
test -z "$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader)"
nvidia-smi --id=0 --query-gpu=name,uuid,compute_cap,driver_version,memory.total,power.limit --format=csv > "$out/gpu.csv"
(cd "$out/source" && sha256sum --quiet -c "$out/sources.sha256")
exec python -B -u "$here/sweep.py" "$out" --base "$base" --reference "$reference" "$@"
