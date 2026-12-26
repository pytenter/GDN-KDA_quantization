#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ "${1:-}" == sh || "${1:-}" == local ]] || { echo 'bash start.sh sh|local [--prepare|--resume|--audit]'; exit 2; }
export P0_SITE="$1"; shift
: "${PREVIOUS:?path to private r2}" "${RUN:?new absolute path}" "${PANEL:?original private formal run, or private panel file}"
export CT_ORIGIN="${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}"
export GDN_COMPACT="${GDN_COMPACT:-1}" P0_PORT="${P0_PORT:-49841}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
id0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ "$id0" == GPU-* ]]
export CUDA_VISIBLE_DEVICES="$id0" MOTIVATION_GPU="$id0" EXT_GPU_UUID="$id0" DEVICE=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC MOTIVATION_DIAGNOSTIC MOTIVATION_TRACE
sha256sum --quiet -c CHECKSUMS.sha256
here=$PWD
source "$CT_ORIGIN/base.sh"
cd "$here"
[[ "$CUDA_VISIBLE_DEVICES" == "$id0" && -x "$PY" && -d "$V" && -d "$M" ]]
export PY V M
exec "$PY" -B -u run.py "$@"
