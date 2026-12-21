#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="$P2_GPU_UUID"
exec 8>"/tmp/.kda-p2-$CUDA_VISIBLE_DEVICES.lock"; flock -n 8
exec 9>"$PWD/ops/single-$SLOT.lock"; flock -n 9
test "$(hostname)" = "$P2_HOST"
test "$(cat private/weights.rc)" = 0
test "$(grep -c ': OK$' private/checks.log)" = 42
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export CUDA_HOME=$P2_TOOLCHAIN_ROOT/toolchains/ling-aime26-cuda-12.8
export CC=$P2_TOOLCHAIN_ROOT/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=$P2_TOOLCHAIN_ROOT/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC" SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export PYTHONPATH="$PWD/src:$PWD/Ling_KDA_FastMTP:$PWD:$P2_TOOLCHAIN_ROOT/src/sglang-v0.5.19/python"
mkdir -p "$PWD/cache/$SLOT"; export TRITON_CACHE_DIR="$PWD/cache/$SLOT/triton" TORCH_EXTENSIONS_DIR="$PWD/cache/$SLOT/torch" CUDA_CACHE_PATH="$PWD/cache/$SLOT/cuda"
export PATH="$P2_TOOLCHAIN_ROOT/.conda/envs/ling-sglang-aime26/bin:$CUDA_HOME/bin:$PATH"
export GDN_EVIDENCE="$PWD/ops/$1" P2_BLOCK="$2" P2_MODE="$3"
mkdir "$GDN_EVIDENCE"
trap 'rc=$?; printf "%s\n" "$rc" >"$GDN_EVIDENCE/exit.rc"; exit "$rc"' EXIT
exec >"$GDN_EVIDENCE/engine.log" 2>&1
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,driver_version,memory.free,power.limit,clocks.sm,temperature.gpu --format=csv
test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
test "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 23500
if [[ "$2" = A1 || "$2" = B || "$2" = N3T ]]; then
  export P2_NUMERIC=${P2_NUMERIC:-aligned}
else
  export P2_NUMERIC=original
fi
tar -czf "$GDN_EVIDENCE/source.tgz" src
sha256sum src/*.py src/single.sh > "$GDN_EVIDENCE/source.sha"
if [ "$2" = UB ];then
  "$PY" -uB src/dflash_adapter.py
else
  "$PY" -uB src/runner.py "$@"
fi
