#!/bin/bash
set -euo pipefail
umask 077
: "${PY:?set Python path}"
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
(cd plan && "$PY" -B check_plan.py && sha256sum --quiet -c plan.sha256)
"$PY" -B scripts/windows.py 4B 9B
"$PY" -B scripts/analyse.py 4B 9B
"$PY" -B scripts/independent.py 4B 9B
"$PY" -B scripts/tail_checks.py
"$PY" -B scripts/findings.py
"$PY" -B scripts/report.py
"$PY" -B scripts/seal.py
sha256sum -c --quiet CHECKSUMS.sha256
