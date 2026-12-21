#!/usr/bin/env bash
set -euo pipefail
export SLOT=1
source runtime.sh
export RUN="$PWD/private" BASE="$P2_DRAFT/model-mtp.safetensors" P27="$PWD/fixed"
export PYTHONPATH="$PWD/Ling_KDA_FastMTP:$PYTHONPATH" HF_HUB_OFFLINE=1 HF_MODULES_CACHE="$PWD/cache/modules" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
gpu(){
 export CUDA_VISIBLE_DEVICES="$P2_GPU_UUID"
 exec 8>"/tmp/.kda-p2-$CUDA_VISIBLE_DEVICES.lock"; flock -n 8
 test "$(cat private/weights.rc)" = 0
 test "$(grep -c ': OK$' private/checks.log)" = 42
 test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,driver_version,memory.free --format=csv
}

: "${SPARE_UUID:?Supply the expected free physical GPU UUID}"
export SPARE_UUID
test "$P2_GPU_UUID" = "$SPARE_UUID"
test "$(hostname)" = "$P2_HOST"
test "$(nvidia-smi -i "$SPARE_UUID" --query-gpu=name --format=csv,noheader)" = 'NVIDIA GeForce RTX 4090'
export FZ="${FZ:-$(dirname "$PWD")/kda_fastmtp_20261220_1633}"
export ENGINE="$PWD/Ling_KDA_FastMTP" OLD_R4="$FZ/private/paired/R4/model-mtp.safetensors" PLAN="$FZ/private/paired/plan.jsonl" FEATURES="$FZ/private/features"
export PYTHONPATH="$PWD/package:$PYTHONPATH" TORCH_EXTENSIONS_DIR="$PWD/cache/1/torch" TRITON_CACHE_DIR="$PWD/cache/1/triton" CUDA_CACHE_PATH="$PWD/cache/1/cuda" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/1/inductor"
export PYTHONPYCACHEPREFIX="$PWD/cache/1/py" TMPDIR="$PWD/cache/1/tmp"
mkdir -p "$TMPDIR"
unset TRAIN_Q EVAL_Q
