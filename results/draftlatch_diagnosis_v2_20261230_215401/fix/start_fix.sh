#!/bin/bash
set -euo pipefail
umask 077
set -a
source "$SITE_FILE"
PREV_RUN="$RUN"
DL_PORT="${DL_PORT:?Provide a private base port in SITE_FILE}"
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
PYTHONDONTWRITEBYTECODE=1
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
PYTHONNOUSERSITE=1
CUDA_DEVICE_ORDER=PCI_BUS_ID
set +a
if [[ $1 == setup ]]; then
 "$SCORE_PY" -B src/stage.py
else
 "$SCORE_PY" -B fix/drive_fix.py "$1"
fi
