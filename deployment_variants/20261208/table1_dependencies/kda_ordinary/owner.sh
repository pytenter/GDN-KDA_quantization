#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
site=/srv/recurrent-assets/ling-kda-20261204
runtime=/srv/recurrent-assets/.conda/envs/ling-sglang-aime26
fp="$site/fp-state-256k-canonical60-20261204/releases/26049c8a47ed15e3e33d9daf7518646f73debf70abae4b7616b51dae616dc922"
leap="$site/leapquant-w16-256k-20261204/releases/c15790a411e861b4b0e397ee3407e97d1c4b6007ee4c3cb6d3f1f97859951df1"
stage="$site/source/stage0-w16-20261203/software/d5a8d98d82bda0c27760a791c9a1d36caa29bedd0169621f84bc292f5aa64745"
slot=${1:?a,b,c}
phase=${2:?1,2}
operation=${3:?gate,formal}
shift 3
[[ $slot == a || $slot == b || $slot == c ]]
[[ $phase == 1 ]]
[[ $operation == gate || $operation == formal ]]
cd "$root"
mkdir -p "$root/attempts"
exec 7>"$root/attempts/owner.lock"
flock -n 7
exec 8>"$site/ops/gpu-check.lock"
flock -n 8
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
gpu=$("$runtime/bin/python" -B -c 'import json,sys;print(json.load(open("campaign.json"))["gpu"][sys.argv[1]])' "$slot")
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "$gpu"
for r in "$fp" "$leap"; do
    (cd "$r" && sha256sum -c --quiet SHA256SUMS)
done

export LING720_SLOT=$slot LING720_ROUND=$phase LING_DEPLOY_ROOT="$site"
export CUDA_VISIBLE_DEVICES="$gpu" STAGE0_UUID="$gpu" STAGE0_MODEL=kda
export STAGE0_PARENT="$site/source/gpu2"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 TRITON_F32_DEFAULT=ieee
export FLA_DISABLE_BACKEND_DISPATCH=1 FLA_FLASH_KDA=0 FLA_TILELANG=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export CUDA_HOME=/srv/recurrent-assets/toolchains/ling-aime26-cuda-12.8
export CC=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-gcc
export CXX=/srv/recurrent-assets/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++
export CUDAHOSTCXX="$CXX" NVCC_CCBIN="$CXX"
export PATH="$runtime/bin:$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$site/cache" HF_HOME="$site/cache/hf"
export TRITON_CACHE_DIR="$site/cache/triton" FLASHINFER_WORKSPACE_BASE="$site/cache/flashinfer"
export CUDA_CACHE_PATH="$site/cache/cuda" RECURRENT_STUDY_ASSETS=/srv/recurrent-assets

CUDA_VISIBLE_DEVICES="" PYTHONPATH="$root/source" "$runtime/bin/python" -B - "$slot" <<'PY'
from pathlib import Path
import sys
from archive import digest, load, verify
slot=sys.argv[1]
path=Path("archive")/f"{slot}.json"
assert digest(path)==load(Path("campaign.json"))["archive"][slot]
assert load(path)==verify(slot)
print("Historical FP32 and original LeapQuant scores verified on their matched slot.",flush=True)
PY

run_one() (
    local mode="$1" release="" executable=ordinary.py rc=0 attempt
    export LING720_MODE=$mode RIFT_ARM=A STAGE0_SPEC_ON=0 STAGE0_SPEC_AUDIT=0
    export RIFT_ACTION=formal DUAL_GATE=0 LING720_GATE_ONLY=0
    [[ $operation != gate ]] || export LING720_GATE_ONLY=1
    case "$mode" in
      fp) release="$fp" ;;
      leap) release="$leap" ;;
      r128|damp16) ;;
      *) return 2 ;;
    esac
    export PYTHONPATH="$root/source:$release:$site/ops/ada:$stage:$site/source/gpu2:/srv/recurrent-assets/src/sglang-v0.5.19/python"
    attempt=$(mktemp -d "$root/attempts/r$phase.$operation.$mode.XXXXXXXX") || return 2
    export STAGE0_SPEC_EVIDENCE="$attempt"
    printf '%s\n' "$attempt" > "$root/attempts/r$phase.$operation.$mode.current"
    printf '%s %s %s %s\n' "$(date -Is)" "$phase" "$operation" "$mode"
    test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" || return 3
    "$runtime/bin/python" -B -u "$root/source/$executable" > "$attempt/worker.log" 2>&1 || rc=$?
    printf '%s\n' "$rc" > "$attempt/exit.code"
    printf '%s %s %s %s exit=%s\n' "$(date -Is)" "$phase" "$operation" "$mode" "$rc"
    test "$rc" -eq 0 || return "$rc"
    test -f "$attempt/qualified.json" || return 4
    if [[ $operation == formal ]]; then test -f "$attempt/complete.json" || return 4; fi
)

if [[ $# -gt 0 ]]; then
    modes=("$@")
else
    modes=(fp r128 damp16 leap)
fi
failed=0
for mode in "${modes[@]}"; do
    if ! run_one "$mode"; then failed=1; fi
done
if [[ $operation == formal && $failed == 0 && ${#modes[@]} == 4 ]]; then
    "$runtime/bin/python" -B "$root/source/records.py" seal "$slot" "$phase"
fi
exit "$failed"
