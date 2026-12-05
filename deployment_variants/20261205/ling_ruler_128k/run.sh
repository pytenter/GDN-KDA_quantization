#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
base=/srv/recurrent-rental/ling-kda-20261204
orig="$base/leapquant-nextn-bcd-256k-20261204"
prior=76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8
release="$orig/releases/$prior"
phase="${1:?audit or formal}"
assigned="${2:?C or D}"
case "$phase" in audit|formal) ;; *) exit 2 ;; esac
case "$assigned" in
C) shard=0; other=D; uuid=${GDN_KDA_GPU_RENTAL_B:?set GDN_KDA_GPU_RENTAL_B} ;;
D) shard=1; other=C; uuid=${GDN_KDA_GPU_RENTAL_C:?set GDN_KDA_GPU_RENTAL_C} ;;
*) exit 2 ;;
esac
here=$(pwd -P)
exec 8>"$base/ops/gpu-check.lock"
flock -n 8
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$uuid"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(cd "$release" && sha256sum -c --quiet SHA256SUMS)
test "$(sha256sum "$release/SHA256SUMS" | cut -d' ' -f1)" = "$prior"
test -f "$orig/endpoints/$assigned/complete.json"
aime_attempt=$(cat "$orig/attempts/$assigned/current")
test "$(cat "$aime_attempt/exit.code")" = "0"
export CUDA_VISIBLE_DEVICES="$uuid" STAGE0_UUID="$uuid" STAGE0_MODEL=kda STAGE0_SPEC_ON=1
export STAGE0_PARENT="$base/source/gpu2"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
runtime=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf"
export TRITON_CACHE_DIR="$base/cache/triton" FLASHINFER_WORKSPACE_BASE="$base/cache/flashinfer"
export CUDA_CACHE_PATH="$base/cache/cuda" RECURRENT_STUDY_ASSETS=/srv/recurrent-assets
stage="$base/source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
export PYTHONPATH="$here:$release:$base/ops/ada:$stage:$base/source/gpu2:/srv/recurrent-assets/src/sglang-v0.5.19/python"
export RULER_PHASE="$phase" RIFT_ACTION=formal STAGE0_SPEC_AUDIT=0
mkdir -p "$here/attempts"
attempt=$(mktemp -d "$here/attempts/$phase-$assigned.XXXXXXXX")
printf '%s\n' "$attempt" > "$here/attempts/$phase-$assigned.current"
printf '%s\n' "$$" > "$attempt/owner.pid"
trap 'rc=$?; printf "%s\n" "$rc" > "$attempt/exit.code"' EXIT
for arm in "$assigned" "$other"; do
    export RIFT_ARM="$arm" STAGE0_SPEC_EVIDENCE="$attempt/$arm"
    mkdir "$STAGE0_SPEC_EVIDENCE"
    destination="$here/outputs/$phase/$arm"
    if [[ -e "$here/pilot-manifest.json" && "$phase" = audit ]]; then
        pilot=(--pilot "$here/pilot-manifest.json")
    else
        pilot=()
    fi
    "$runtime/bin/python" -B -u "$here/run_ruler.py" "$here/data" "$destination" "$aime_attempt/formal/manifest.json" \
        --shard "$shard" "${pilot[@]}" > "$STAGE0_SPEC_EVIDENCE/worker.log" 2>&1
done
if [[ "$phase" = formal ]]; then
    "$runtime/bin/python" -B "$here/summarize.py" "$here" --results-dir "$here/outputs" --expect 50 > "$attempt/summary.log"
fi
