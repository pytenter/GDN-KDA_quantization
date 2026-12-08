#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd -P)
model=$1
shift
case "$model" in
  gdn) gpu="${RULER_GDN_GPU_UUID:?Set the RULER GPU UUID}" ;;
  kda) gpu="${RULER_KDA_GPU_UUID:?Set the RULER GPU UUID}" ;;
  *) exit 2 ;;
esac
study=$(cd "$root/../.." && pwd -P)
frozen="$study/run/dual_4090_splitverify_replay_20261204.n5KCF3"
control="$root/controls/$model"
mkdir -p "$control"
exec 7>"$control/owner.lock"
flock -n 7
exec 8>"$study/run/$model.gpu.lock"
flock -n 8
exec 9>"$frozen/$model.lock"
flock -n 9
owner=$(mktemp -d "$control/owner.XXXXXXXX")
printf '%s\n' "$owner" > "$control/owner.current"
printf '%s\n' "$$" > "$owner/owner.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$owner/exit.code"' EXIT
py=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26/bin/python
sglang=/srv/recurrent-assets/src/sglang-v0.5.19
export GDN_BASE_DEPLOYMENT="$frozen"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$root/source:$frozen:$study:$sglang/python"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CC"
export PATH="$(dirname "$py"):$CUDA_HOME/bin:$PATH"
cd "$root"
git -C "$sglang" rev-parse HEAD > "$owner/sglang_commit.txt"
nvidia-smi -i "$gpu" --query-gpu=name,uuid,power.limit,driver_version,memory.total,memory.free --format=csv,noheader > "$owner/device.csv"
"$py" -B -u source/drive.py "$model" "$@" > "$owner/driver.log" 2>&1
