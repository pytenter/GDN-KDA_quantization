#!/usr/bin/env bash
set -euo pipefail
export SLOT=0
source env.sh
exec 8>"/tmp/.kda-p2-$P2_GPU_UUID.lock";flock -n 8
exec 9>"$PWD/ops/single-$SLOT.lock";flock -n 9
test "$(hostname)" = "$P2_HOST"
test -z "$(nvidia-smi -i "$P2_GPU_UUID" --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$P2_GPU_UUID" CUBLAS_WORKSPACE_CONFIG=:4096:8
"$PY" -uB src/calibrate.py fit
