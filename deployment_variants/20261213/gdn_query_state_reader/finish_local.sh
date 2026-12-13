#!/usr/bin/env bash
# Coordinate the frozen test and CPU evaluation through an already verified SSH route.
set -euo pipefail
local_run=$1
prior_run=$2
remote_run=$3
route=$4
prior_sources=$5
shift 5
project_code=$(cd "$(dirname "$0")" && pwd)
python="$local_run/.analysis-env/bin/python"
while true; do
    code=$("$@" "cd $remote_run && if test -f ops/cost.exit; then cat ops/cost.exit; fi")
    [[ -n "$code" ]] && break
    sleep 25
done
test "$code" = 0
"$@" "cd $remote_run && cat gpu-cost.json" > "$local_run/gpu-cost.json.tmp"
mv "$local_run/gpu-cost.json.tmp" "$local_run/gpu-cost.json"
export PYTHONPATH="$project_code:$prior_sources"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
if [[ ! -f "$local_run/fit/decision-freeze.json" ]]; then
    "$python" -u "$project_code/decision.py" freeze "$local_run" "$prior_run" > "$local_run/logs/decision-freeze.log" 2>&1
fi
expected=$(shasum -a 256 "$local_run/fit/decision-freeze.json" | cut -d " " -f1)
"$@" "cd $remote_run && cat > decision-freeze.incoming && test \"\$(sha256sum decision-freeze.incoming | cut -d ' ' -f1)\" = '$expected' &&
    if ! test -f decision-freeze.json; then mv decision-freeze.incoming decision-freeze.json; fi &&
    test \"\$(sha256sum decision-freeze.json | cut -d ' ' -f1)\" = '$expected' &&
    sha256sum decision-freeze.json > ops/decision-freeze.sha256 &&
    if ! test -s ops/test.exit && ! tmux has-session -t =gdn-query-reader-test 2>/dev/null; then
        tmux new-session -d -s gdn-query-reader-test \"cd $remote_run && MOTIVATION_GPU=${MOTIVATION_GPU:?Set_MOTIVATION_GPU} bash source/test_reader.sh > logs/test-driver.log 2>&1\";
    fi" < "$local_run/fit/decision-freeze.json"
"$python" -u "$project_code/sync_reader.py" "$route" "$local_run" "$remote_run" test
"$@" "cd $remote_run && cat ops/test-launch.json" > "$local_run/ops/test-launch.json"
date -u +%FT%TZ > "$local_run/ops/independent.start"
rc=0
{
    "$python" -u "$project_code/train_reader.py" evaluate "$local_run" "$prior_run" > "$local_run/logs/independent-fit.log" 2>&1 &&
    "$python" -u "$project_code/decision.py" evaluate "$local_run" "$prior_run" > "$local_run/logs/independent-policy.log" 2>&1 &&
    "$python" -u "$project_code/measure.py" "$local_run" "$prior_run" > "$local_run/logs/independent-metrics.log" 2>&1
} || rc=$?
printf "%s\n" "$rc" > "$local_run/ops/independent.exit"
date -u +%FT%TZ > "$local_run/ops/independent.end"
exit "$rc"
