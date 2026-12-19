#!/usr/bin/env bash
# Run offline on public hashes, scores and timings. Never enter a model environment.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$S/../../.." && pwd)
A="$R/results/kda_mtp_p32a_short_chain_20261219_1743"
B="$R/results/kda_mtp_p32b_execution_20261219_1836"
D="$R/results/$(basename "$S")"
PY=$(command -v "${PYTHON:-python3}")
PY=$("$PY" -c 'import os,sys; print(os.path.abspath(sys.executable))')
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
(cd "$A"; shasum -a 256 -c "$S/parents_a.sha" >/dev/null)
(cd "$B"; shasum -a 256 -c "$S/parents_b.sha" >/dev/null)
(cd "$S"; shasum -a 256 -c source.sha >/dev/null; shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$D"; shasum -a 256 -c SHA256SUMS >/dev/null)
W=$(mktemp -d)
trap 'rm -rf -- "$W"' EXIT
cp -pR "$D/." "$W/"
(cd "$S"; "$PY" tests.py "$W")
"$PY" "$S/prior.py" "$B" "$W"
"$PY" "$S/prior_trace.py" "$A" "$W"
"$PY" "$S/lineage.py" "$W" "$A" "$B"
for step in analyze behavior independent tables figure;do "$PY" "$S/$step.py" "$W";done
(cd "$W";shasum -a 256 -c SHA256SUMS >/dev/null)
echo "Pass: regenerated tables, paired intervals, per-request audit and independent replay agree."
