#!/bin/bash
set -eu -o pipefail
umask 077
ROOT=$(cd "$(dirname "$0")"/.. && pwd)
cd "$ROOT"
source "$(cat ops/origin)"/base.sh
cd "$ROOT"
exec 8>ops/main.lock
flock -n 8 || exit 70
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test -f checks/qualification.json
"$PY" -B code/progress.py >>ops/progress.jsonl 2>>ops/progress.log &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
date -Is >>ops/started
rc=0
"$PY" -B GDN_TAU40_CrossTask/supervise.py --run "$ROOT" --repo "$ROOT" --adapter "$ROOT/code/adapter.py" || rc=$?
echo "$rc" >ops/last.rc
date -Is >>ops/finished
"$PY" -B code/progress.py --once >>ops/progress.jsonl 2>>ops/progress.log || true
exit "$rc"
