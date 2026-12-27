#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${RUN:?absolute path for dual 2048 run}"
export RUN
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum --quiet -c CHECKSUMS.sha256
else
  shasum -a 256 -c CHECKSUMS.sha256 >/dev/null
fi
exec "${QUALITY_PYTHON:-python3}" -B -u launch.py "$@"
