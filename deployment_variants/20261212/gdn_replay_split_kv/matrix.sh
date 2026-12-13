#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
python="${GDN_BENCH_PYTHON:-python3}"
study=${GDN_VERIFY_PREVIOUS_STUDY:?Original continuous decode study directory}
"$python" -c 'import json; assert json.load(open("qualification.json"))["passed"]'

run_once() {
    local name=$1
    if [[ -f "ops/$name.exit" ]]; then
        [[ $(cat "ops/$name.exit") = 0 ]]
        "$python" -c 'import json, sys; assert json.load(open(sys.argv[1]))["passed"]' "results/$name/complete.json"
    else
        bash source/run.sh "$@"
    fi
}

run_once extend-throughput extend throughput
run_once grouped-throughput grouped throughput
run_once grouped-profile grouped profile
run_once extend-profile extend profile
"$python" -B source/summarize.py . --pair extend-throughput grouped-throughput \
    --pair extend-profile grouped-profile > logs/pairs-summary.log
run_once positions grouped positions
"$python" -B source/summarize.py . --positions-reference "$study" > logs/positions-summary.log
