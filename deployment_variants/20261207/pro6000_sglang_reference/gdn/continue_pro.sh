#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
root="$PWD"
base=$(cd ../.. && pwd)
export PATH="$base/env/sglang/bin:/usr/bin:/bin:$PATH"
exec 10>>"$root/continuation.lock"
flock -n 10 || exit 4
while ! grep -q '^start kda fp B b1' logs/start-kda.log; do
    if ! ps -p 19102 -o args= | grep -q 'source/start_kda.sh'; then
        echo 'KDA initial owner closed before releasing its 4K phase.'
        break
    fi
    sleep 30
done
# The first KDA4K cohort and any other timing owner finish before this repeats
# missing GDN baseline points and proceeds up the capacity ladder.
python source/drive.py baseline --model gdn
for model in gdn kda; do
    python -u source/qualify_windows.py --model "$model" --budgets 1024 2048 4096 8192 --attempt-tag=-trace
done
python -u source/drive.py windows
python source/summarize.py "$root"
if [ -s inputs/dual4090-final-budget.json ]; then
    k=$(python -c 'import json; print(json.load(open("inputs/dual4090-final-budget.json"))["common_budget"])')
    for model in gdn kda; do
        python -u source/qualify_windows.py --model "$model" --precision fp --budgets "$k" --attempt-tag=-trace
    done
    python -u source/drive.py main --budget "$k"
    python source/summarize.py "$root"
else
    echo 'The validated dual-4090 shared budget is pending. Candidate window receipts are retained.'
fi
