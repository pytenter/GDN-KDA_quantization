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
test "$(cat checkrc1)" = 0
test -s deploy/4B/out/long-SD/accepted.json
test ! -e "$1"
"$SCORE_PY" -B tools/mtp_one.py "$1"
