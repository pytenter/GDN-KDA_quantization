#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "$RUN" "$AB4_PY" "$PREVIOUS"
export CT_ORIGIN="$(realpath -- "${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}")"
export AB4_PY RUN PREVIOUS
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONOPTIMIZE EARLY_SYNC_DIAGNOSTIC
sha256sum -c --quiet CHECKSUMS.sha256
"$AB4_PY" -B selftest.py
exec "$AB4_PY" -B run.py "$@"
