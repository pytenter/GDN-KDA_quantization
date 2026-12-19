#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export RESULTS="$PWD/results"
py=${PYTHON:-python3}
for file in cpu_cases test_statistics; do "$py" -B "src/$file.py" "$RESULTS"; done
(tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT; project=$PWD; cd "$tmp"; mkdir frozen; cp "$RESULTS/panel.csv" frozen/; "$py" -B "$project/src/split_plan.py" check "$RESULTS/natural.csv")
for file in micro_stats mechanism online_stats fork_stats chart;do "$py" -B "src/$file.py"; done
"$py" -B src/verify.py > results/verification.json
"$py" -B src/make_report.py --micro
"$py" -B src/make_report.py
cat results/verification.json
