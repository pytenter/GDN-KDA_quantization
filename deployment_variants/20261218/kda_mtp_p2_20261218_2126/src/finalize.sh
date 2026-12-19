#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
: "${MIRROR:?set private directory}"
: "${RESULTS:?set public output directory}"
: "${PYTHON:=python3}"
export PYTHON
mkdir -p "$RESULTS"
p(){ "$PYTHON" -B "$@"; }
p diagnosis.py "$MIRROR"
p seed_check.py "$MIRROR/ops/b-seed01"
p provenance.py "$MIRROR"
p extract.py "$MIRROR"
p branch_export.py "$MIRROR"
p matched.py "$MIRROR"
bash recalc.sh "$RESULTS"
p check_bundle.py "$RESULTS"
cp REPRODUCE.md "$RESULTS/"
mkdir -p "$RESULTS"/analysis
cp tables.py cost.py plot.py online_stats.py fork_stats.py oracle.py report.py recalc.sh check_bundle.py "$RESULTS"/analysis/
p - <<'PY'
import os,hashlib
from pathlib import Path
r=Path(os.environ['RESULTS'])
with (r/'SHA256SUMS').open('w') as f:
 for p in sorted(r.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS':
   print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(r),sep='  ',file=f)
PY
