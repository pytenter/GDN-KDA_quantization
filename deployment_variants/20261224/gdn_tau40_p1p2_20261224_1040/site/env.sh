#!/bin/bash
# Public template. The two prior pilot directories and the original runtime stay private.
set -euo pipefail
umask 077
export RUNROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export KIT=$RUNROOT/kit PILOT=$RUNROOT/pilot CACHE=$RUNROOT/cache
: "${PRIOR_RUNS:?Set the two absolute pilot run directories joined by a colon}"
: "${PREVIOUS:?Set the absolute parent run containing deploy/P2 and manifest.private.json}"
export PRIOR_RUNS PREVIOUS
export CT_ORIGIN=$(cat "${PRIOR_RUNS%%:*}/ops/origin")
source "$CT_ORIGIN/base.sh"
export PATH="$(dirname "$PY"):$PATH" SITE_RUN="$KIT/site_run.py" SITE_REPORT="$RUNROOT/site/report.sh" CT_HISTORY="$RUNROOT/site/history.json"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
cd "$RUNROOT"
