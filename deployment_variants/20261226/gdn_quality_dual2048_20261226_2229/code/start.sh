#!/usr/bin/env bash
# Internal worker. Launch via quality.sh to keep the run manifest and locks.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${P0C:?private P0-C run with DONE.json and deploy/}" "${CT_ORIGIN:?P0-C base.sh directory}" "${RUN:?private lane}" "${PREVIOUS:?private P0-C PREVIOUS path}"
export P0C CT_ORIGIN RUN PREVIOUS
export P0_SITE=local CUDA_DEVICE_ORDER=PCI_BUS_ID
export GDN_COMPACT=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC MOTIVATION_DIAGNOSTIC MOTIVATION_TRACE
sha256sum --quiet -c CHECKSUMS.sha256
case "$QUALITY_MODEL" in
  9B) physical=0 ;;
  4B) physical=1 ;;
  *) exit 2 ;;
esac
export DEVICE="$physical"
bound="$(nvidia-smi -i "$physical" --query-gpu=uuid --format=csv,noheader)"
[[ "$bound" == GPU-* && "$bound" == "$QUALITY_UUID" ]]
export CUDA_VISIBLE_DEVICES="$bound" MOTIVATION_GPU="$bound" EXT_GPU_UUID="$bound" P0_UUID="$bound"
here=$PWD
source "$CT_ORIGIN/base.sh"
cd "$here"
[[ "$CUDA_VISIBLE_DEVICES" == "$QUALITY_UUID" && "$DEVICE" == "$physical" && "$P0_UUID" == "$QUALITY_UUID" && -x "$PY" && -d "$V" && -d "$M" ]]
export PY V M
exec "$PY" -B -u generate.py "$@"
