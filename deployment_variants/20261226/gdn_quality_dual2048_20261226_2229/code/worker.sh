#!/usr/bin/env bash
set -euo pipefail
umask 077
pkg=$(cd "$(dirname "$0")" && pwd)
dev=$1
[[ "$P0_SITE" == local && "$P0_UUID" == GPU-* && "$dev" == "$DEVICE" ]]
[[ ( "$dev" == 0 && "$2" == 9B ) || ( "$dev" == 1 && "$2" == 4B ) ]]
[[ "$QUALITY_MODEL" == "$2" && "$7" == 2048 ]]
[[ "$QUALITY_ROLE" == A0 || "$QUALITY_ROLE" == A1 || "$QUALITY_ROLE" == Spec ]]
export DEVICE="$dev"
D="$RUN"; model=$2; export TASK=$3 CROSS_AR=$4 P0_BACKEND=$5 P0_MODE=$6 Q4_LIMIT=$7
check_mask(){
 [[ "$P0_UUID" == "$bound" && "$CUDA_DEVICE_ORDER" == PCI_BUS_ID && "$CUDA_VISIBLE_DEVICES" == "$bound" && "$DEVICE" == "$dev" ]]
 [[ "$(nvidia-smi -i "$dev" --query-gpu=uuid --format=csv,noheader)" == "$bound" ]]
}
bound=$P0_UUID
export CUDA_VISIBLE_DEVICES="$bound" MOTIVATION_GPU="$bound" EXT_GPU_UUID="$bound"
check_mask
source "$CT_ORIGIN/base.sh"
check_mask
[[ "$model" == "$QUALITY_MODEL" && "$Q4_LIMIT" == 2048 ]]
if [[ "$model" == 9B ]];then M="$V/models/Qwen3.5-9B";fi
export M
source "$V/src/env_gpu.sh"
check_mask
[[ "$PY" -ef "$python" && "$MOTIVATION_GPU" == "$bound" && "$EXT_GPU_UUID" == "$bound" ]]
export P12_RUN="$(basename "$D")" P12_DIGEST="$(sha256sum "$D/protocol.json" |cut -d' ' -f1)"
export P12_PHASE="$P0_MODE" ABL_MODE=m1formal
case "$P0_MODE" in qual|hqual) export ABL_MODE=p1check;; diag) export ABL_MODE=p1profile;; esac
suite=online
if [[ "$P0_BACKEND" == A ]];then export ABL_MODE=ar;suite=ar;fi
export W="$D/deploy/$model" ABL_PANEL="$D/deploy/$model"
export Q4_JOBS="$W/plans/$TASK.json" AUDIT_HASH="$(cat "$W/plans/$TASK.sha")"
export PYTHONPATH="$W/src:$PYTHONPATH" SMOKE=0 EXT_PROFILE=0 PYTHONNOUSERSITE=1
export TRITON_CACHE_DIR="$W/cache/$dev/triton" FLASHINFER_WORKSPACE_BASE="$W/cache/$dev" TOKENIZERS_PARALLELISM=false
export HF_MODULES_CACHE="$W/cache/$dev/modules" PYTHONPYCACHEPREFIX="$W/cache/$dev/bytecode"
export CUDA_CACHE_PATH="$D/cache/$dev/nv" TORCH_EXTENSIONS_DIR="$D/cache/$dev/torch_ext" TORCHINDUCTOR_CACHE_DIR="$D/cache/$dev/inductor"
export SGLANG_JIT_CACHE_DIR="$D/cache/$dev/jit"
if [[ "$P0_SITE" == local && -z "${NVCC_PREPEND_FLAGS:-}" && -x "$HOME/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++" ]];then
 export NVCC_PREPEND_FLAGS="-ccbin=$HOME/.conda/envs/spatialcoc/bin/x86_64-conda-linux-gnu-g++"
fi
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC MOTIVATION_DIAGNOSTIC MOTIVATION_TRACE
cd "$W"; sha256sum --quiet -c engine.sha256
test "$AUDIT_HASH" == "$(sha256sum "$Q4_JOBS"|cut -d' ' -f1)"
cd "$V";check_mask
"$PY" -B - <<'PY'
import os,torch
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert p.name=='NVIDIA GeForce RTX 4090' and 'GPU-'+str(p.uuid).removeprefix('GPU-')==os.environ['P0_UUID']
PY
check_mask
"$PY" -B -u "$W/src/online3.py" "$W/out/$TASK" --suite "$suite" --tuning "$W/plans/$TASK.cfg" --repeat 0
test -s "$W/out/$TASK/complete.json"
