#!/usr/bin/env bash
# Safe to restart after a preflight failure with a new stage name. Do not change frozen scientific files between retries.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec 5>ops/offline.lock
flock -n 5
scan=$1
follow=$2
trap 'rc=$?; echo "$rc" >"ops/after-$follow.rc"' EXIT
while [[ ! -f ops/$scan.rc ]]; do sleep 5; done
test "$(cat ops/$scan.rc)" = 0
test -e "ops/$scan/pass.json"
"$PY" unpack.py scan results
if [[ ! -e frozen/short.json ]]; then
  "$PY" learn.py results
  cp results/short.json frozen/short.json
fi
cmp frozen/short.json results/short.json
for f in shared.py adapt/decision.py; do
 if [[ -e "src/${f##*/}" ]]; then cmp "$f" "src/${f##*/}"; else cp "$f" src/;fi
done
bash run.sh "$follow" paired32
"$PY" unpack.py branch results
"$PY" check_gate.py results
if [[ "$(cat frozen/eligible.json)" != '[]' ]];then
  bash run.sh "mix-$follow" combo32
  "$PY" unpack.py both results
fi
echo 'GPU collection and pairing complete'
