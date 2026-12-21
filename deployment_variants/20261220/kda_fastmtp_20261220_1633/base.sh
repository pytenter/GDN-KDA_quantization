#!/usr/bin/env bash
set -euo pipefail
export SLOT=0
source runtime.sh
export RUN="$PWD/private" BASE="$P2_DRAFT/model-mtp.safetensors" P27="$PWD/fixed"
export PYTHONPATH="$PWD/Ling_KDA_FastMTP:$PYTHONPATH" HF_HUB_OFFLINE=1 HF_MODULES_CACHE="$PWD/cache/modules" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
gpu(){
 export CUDA_VISIBLE_DEVICES="$P2_GPU_UUID"
 exec 8>"/tmp/.kda-p2-$CUDA_VISIBLE_DEVICES.lock"; flock -n 8
 test "$(cat private/weights.rc)" = 0
 test "$(grep -c ': OK$' private/checks.log)" = 42
 test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
 nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,driver_version,memory.free --format=csv
}
