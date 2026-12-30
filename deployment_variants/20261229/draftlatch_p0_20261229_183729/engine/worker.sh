#!/usr/bin/env bash
set -euo pipefail
umask 077
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$8"
source "$CT_ORIGIN/base.sh"
dev=$1
model=$2
export DEVICE="$dev" TASK="$3" CROSS_AR="$4" P12_PHASE="$5" ABL_MODE="$6" Q4_LIMIT="$7"
bound=$8
D=$9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$bound" MOTIVATION_GPU="$bound" EXT_GPU_UUID="$bound"
if [[ $model == 9B ]];then M="$V/models/Qwen3.5-9B";fi
export M
source "$V/src/env_gpu.sh"
[[ "$PY" -ef "$python" && "$CUDA_VISIBLE_DEVICES" == "$bound" && "$DEVICE" == "$dev" ]]
[[ "$MOTIVATION_GPU" == "$bound" && "$EXT_GPU_UUID" == "$bound" ]]
[[ "$(nvidia-smi -i "$dev" --query-gpu=uuid --format=csv,noheader)" == "$bound" ]]
export W="$D/deploy/$model" ABL_PANEL="$D/deploy/$model" DL_REFIT="$D/refit.json"
export P12_RUN="$(basename "$D")" P12_DIGEST="$(sha256sum "$D/protocol.json"|cut -d' ' -f1)"
export Q4_JOBS="$W/plans/$TASK.json" AUDIT_HASH="$(cat "$W/plans/$TASK.sha")"
export PYTHONPATH="$W/src:${PYTHONPATH:-}" SMOKE=0 EXT_PROFILE=0 PYTHONNOUSERSITE=1
export TRITON_CACHE_DIR="$W/cache/$dev/triton" FLASHINFER_WORKSPACE_BASE="$W/cache/$dev" TOKENIZERS_PARALLELISM=false
export HF_MODULES_CACHE="$W/cache/$dev/modules" PYTHONPYCACHEPREFIX="$W/cache/$dev/bytecode"
export CUDA_CACHE_PATH="$D/cache/$dev/nv" TORCH_EXTENSIONS_DIR="$D/cache/$dev/torch_ext" TORCHINDUCTOR_CACHE_DIR="$D/cache/$dev/inductor"
export SGLANG_JIT_CACHE_DIR="$D/cache/$dev/jit"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC MOTIVATION_DIAGNOSTIC MOTIVATION_TRACE
cd "$W"
sha256sum --quiet -c engine.sha256
test "$AUDIT_HASH" == "$(sha256sum "$Q4_JOBS"|cut -d' ' -f1)"
mkdir -p "$W/out/$TASK"
suite=online
if [[ $ABL_MODE == ar ]];then suite=ar;fi
cd "$V"
"$PY" -B - <<'PY'
import os,torch
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert p.name=='NVIDIA GeForce RTX 4090' and 'GPU-'+str(p.uuid).removeprefix('GPU-')==os.environ['CUDA_VISIBLE_DEVICES']
PY
"$PY" -B -u "$W/src/online3.py" "$W/out/$TASK" --suite "$suite" --tuning "$W/frozen.json" --repeat 0
test -s "$W/out/$TASK/complete.json"
