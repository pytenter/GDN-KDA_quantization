#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
python="${GDN_BENCH_PYTHON:-python3}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="${1:?isolated CPU analysis dependencies}"
export MPLCONFIGDIR="$root/analysis-source/matplotlib-cache"

await_finish() {
    local receipt=$1 session=$2
    while [[ ! -f "$receipt" ]]; do
        if ! tmux has-session -t "=$session" 2>/dev/null; then
            test -f "$receipt"
            break
        fi
        sleep 20
    done
}

cpu() {
    nice -n 10 "$python" -B "analysis-source/$1" "${@:2}"
}

await_finish ops/collection.end gdn-state-aware-collect
test "$(cat ops/dense.exit)" = 0
cpu analyze.py . --phase original
cpu analyze.py . --phase dense
cpu figures.py .
cpu report.py .
date -u +%FT%TZ > ops/replay-analysis.end

await_finish online-job/ops/driver.end gdn-state-aware-online
cpu online_stats.py online-job analysis-online
cpu report.py .
date -u +%FT%TZ > ops/online-analysis.end
