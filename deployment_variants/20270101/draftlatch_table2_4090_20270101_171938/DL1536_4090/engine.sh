#!/usr/bin/env bash
set -euo pipefail
umask 077
dev="$DL_GPU"; bound="$DL_UUID"; model="$1"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$bound"
source "$CT_ORIGIN/base.sh"
export DEVICE="$dev" TASK="$2" CROSS_AR="$3" P12_PHASE="$4" ABL_MODE="$5" Q4_LIMIT="$6"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$bound" MOTIVATION_GPU="$bound" EXT_GPU_UUID="$bound"
if [[ $model == 9B ]];then M="$V/models/Qwen3.5-9B";fi
export M
source "$V/src/env_gpu.sh"
[[ "$M" -ef "$DL_MODEL_PATH" && "$PY" -ef "$DL_PY" && "$CUDA_VISIBLE_DEVICES" == "$bound" && "$DEVICE" == "$dev" ]]
[[ "$MOTIVATION_GPU" == "$bound" && "$EXT_GPU_UUID" == "$bound" ]]
[[ "$(nvidia-smi -i "$dev" --query-gpu=uuid --format=csv,noheader)" == "$bound" ]]
export W="$DL_ROOT/deploy/$model" ABL_PANEL="$DL_ROOT/deploy/$model"
export P12_RUN="$DL_RUN_TAG" P12_DIGEST="$DL_RUN_TAG"
export Q4_JOBS="$W/plans/$TASK.json" AUDIT_HASH="$DL_PLAN_SHA"
export PYTHONPATH="$W/src:${PYTHONPATH:-}" SMOKE=0 EXT_PROFILE=0 PYTHONNOUSERSITE=1
D="$DL_ROOT/cache/$dev/$model"
export TRITON_CACHE_DIR="$D/triton" FLASHINFER_WORKSPACE_BASE="$D" TOKENIZERS_PARALLELISM=false
export HF_MODULES_CACHE="$D/modules" PYTHONPYCACHEPREFIX="$D/bytecode"
export CUDA_CACHE_PATH="$D/nv" TORCH_EXTENSIONS_DIR="$D/torch_ext" TORCHINDUCTOR_CACHE_DIR="$D/inductor" SGLANG_JIT_CACHE_DIR="$D/jit"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC MOTIVATION_DIAGNOSTIC MOTIVATION_TRACE
cd "$W"
sha256sum --quiet -c engine.sha256
test "$AUDIT_HASH" == "$(sha256sum "$Q4_JOBS"|cut -d' ' -f1)"
mkdir -p "$W/out/$TASK" "$D"
suite=online
if [[ $ABL_MODE == ar ]];then suite=ar;fi
cd "$V"
exec "$PY" -B -u "$W/src/online3.py" "$W/out/$TASK" --suite "$suite" --tuning "$W/frozen.json" --repeat 0

