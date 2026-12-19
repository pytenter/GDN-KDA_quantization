#!/usr/bin/env bash
set -euo pipefail
export RESULTS="$(cd "$1" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
cd "$(dirname "$0")"
for file in online_stats cost fork_stats plot report;do "${PYTHON:-python3}" -B "$file.py";done
