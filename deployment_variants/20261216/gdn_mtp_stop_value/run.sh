#!/usr/bin/env bash
set -euo pipefail
s="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$s/../data/strict.npz" ]]; then
  base="$(cd "$s/.." && pwd)"
  ref="$base/run"
  tables="$base/results"
  export SV_DATA="$base/data"
else
  base="$(cd "$s/../../.." && pwd)"
  ref="$base/run/gdn_mtp_stop_value_20261216"
  tables="$base/results/gdn_mtp_stop_value_20261216"
  export SV_DATA="$ref/data"
fi
dest="${1:-$base/reproduced_stop_value}"
if [[ -e "$dest" ]]; then
  echo "Choose a new destination for clean replay. Already exists: $dest" >&2
  exit 1
fi
mkdir -p "$dest/run/logs" "$dest/results"
dest="$(cd "$dest" && pwd)"
export SV_RUN="$dest/run" SV_OUT="$dest/results"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR="$dest/.mpl-cache"
for phase in nested events train evaluate check tail_feature veto diagnose charts report; do
 echo "Running $phase"
 "${PYTHON:-python3}" -Bu "$s/$phase.py" 2>&1 | tee "$SV_RUN/logs/$phase"
done
cp "$s/REPRODUCE.md" "$SV_OUT/"
"${PYTHON:-python3}" -Bu "$s/verify.py" "$ref" "$tables" | tee "$SV_RUN/logs/verify"
echo "$SV_OUT/REPORT.md"
