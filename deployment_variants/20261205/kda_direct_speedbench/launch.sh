#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "${1:?new benchmark workspace}" && pwd -P)
slot="${2:?card_1 or card_2}"
base="${KDA_DEPLOY_ROOT:?admitted deployment directory}"
runtime="${KDA_RUNTIME:?SGLang Python environment}"
sglang="${KDA_SGLANG_SOURCE:?SGLang checkout Python directory}"
uuid="${SPEED_GPU:?physical GPU UUID}"
release_sha=76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8
release="$base/leapquant-nextn-bcd-256k-20261204/releases/$release_sha"
stage="$base/source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
: "${CUDA_HOME:?}" "${CC:?}" "${CXX:?}" "${RECURRENT_STUDY_ASSETS:?}" "${DIRECT_GIT_BASE:?}"
cd "$here"
exec 8>"$base/ops/gpu-check.lock"
flock -n 8
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$uuid"
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
(cd "$release" && sha256sum -c --quiet SHA256SUMS)
test "$(sha256sum "$release/SHA256SUMS" | cut -d' ' -f1)" = "$release_sha"
export CUDA_VISIBLE_DEVICES="$uuid" STAGE0_UUID="$uuid" STAGE0_MODEL=kda
export SPEED_RUN_ROOT="$here" STAGE0_PARENT="$base/source/gpu2"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME CC CXX RECURRENT_STUDY_ASSETS DIRECT_GIT_BASE
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$base/cache" HF_HOME="$base/cache/hf"
export TRITON_CACHE_DIR="$base/cache/triton" FLASHINFER_WORKSPACE_BASE="$base/cache/flashinfer"
export CUDA_CACHE_PATH="$base/cache/cuda"
export PYTHONPATH="$here/source:$release:$base/ops/ada:$stage:$base/source/gpu2:$sglang"
case "$slot" in
    card_1) order=(FP_AR DIRECT_AR DIRECT_F) ;;
    card_2) order=(DIRECT_F DIRECT_AR FP_AR) ;;
    *) exit 2;;
esac

run() (
    local phase="$1" arm="$2" label="$3" rc
    export DIRECT_SPEED_ARM="$arm" SPEED_PHASE="$phase" RIFT_ACTION=formal
    export STAGE0_SPEC_ON=0 STAGE0_SPEC_AUDIT=0 DUAL_GATE=0 SPEED_ARM="$arm" RIFT_ARM=A
    if [[ "$arm" == DIRECT_F ]]; then
        export STAGE0_SPEC_ON=1 SPEED_ARM=F RIFT_ARM=D
        if [[ "$phase" == qual ]]; then export STAGE0_SPEC_AUDIT=1 DUAL_GATE=1; fi
    fi
    mkdir -p attempts
    export STAGE0_SPEC_EVIDENCE
    STAGE0_SPEC_EVIDENCE=$(mktemp -d "$here/attempts/$label.XXXXXXXX")
    printf '%s\n' "$STAGE0_SPEC_EVIDENCE" > "$here/attempts/$label.current"
    printf '%s %s\n' "$(date -Is)" "$label"
    if "$runtime/bin/python" -B -u "$here/source/run_direct.py" "$here" > "$STAGE0_SPEC_EVIDENCE/worker.log" 2>&1; then
        rc=0
    else
        rc=$?
    fi
    printf '%s\n' "$rc" > "$STAGE0_SPEC_EVIDENCE/exit.code"
    printf '%s %s exit=%s\n' "$(date -Is)" "$label" "$rc"
    return "$rc"
)

operation="${3:-all}"
if [[ "$operation" == qual || "$operation" == all ]]; then
    if run qual DIRECT_F qual-F; then
        test -s "$(cat attempts/qual-F.current)/gate.json"
    else
        echo 'DIRECT_F qualification failed; its formal requests are held.'
    fi
fi
if [[ "$operation" == qual ]]; then exit 0; fi
if [[ "$operation" == one ]]; then order=("${4:?requested arm}"); fi
if [[ "$operation" != formal && "$operation" != one && "$operation" != all ]]; then exit 2; fi
for arm in "${order[@]}"; do
    if [[ "$arm" == DIRECT_F ]]; then
        q=$(cat attempts/qual-F.current)
        if [[ $(cat "$q/exit.code") != 0 || ! -s "$q/gate.json" ]]; then continue; fi
    fi
    run formal "$arm" "$arm" || true
done
