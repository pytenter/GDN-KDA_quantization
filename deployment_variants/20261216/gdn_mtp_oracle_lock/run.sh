#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
cd "$root"
py=${PYTHON:-"$root/run/gdn_query_state_reader_20261213T0556Z/.analysis-env/bin/python"}
if [[ ! -x "$py" ]]; then py=python3; fi
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export LOCK_RUN=${LOCK_RUN:-"$root/run/gdn_mtp_oracle_lock_20261216"} LOCK_RESULT=${LOCK_RESULT:-"$root/results/gdn_mtp_oracle_lock_20261216"}
mkdir -p "$LOCK_RUN/logs" "$LOCK_RESULT"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$LOCK_RUN/mpl}"
for step in recover audit baseline metrics robust account test_lock charts report; do
  echo "$step"
  "$py" -Bu "$here/$step.py" 2>&1 | tee "$LOCK_RUN/logs/$step.log"
done
