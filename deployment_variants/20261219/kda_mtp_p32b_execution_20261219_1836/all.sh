#!/bin/bash
# Recreate public statistics, keeping every raw receipt read-only.
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
P=${PYTHON:-python3}
d=${1:-../../../results/kda_mtp_p32b_execution_20261219_1836}
a=${2:-../../../results/kda_mtp_p32a_short_chain_20261219_1743}
"$P" check_source.py "$d"
"$P" prior.py "$a" "$d"
"$P" online.py "$d" natural
"$P" cause.py "$d"
"$P" gaps.py "$d"
"$P" estimate.py "$d"
"$P" ablate.py "$d"
"$P" accept_stats.py "$d"
"$P" online.py "$d" closed
"$P" verify.py "$d" "$a"
"$P" independent.py "$d"
"$P" feedback.py "$d" "$a"
"$P" tables.py "$d"
"$P" chart.py "$d"
