#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 8>ops/finalize.lock
flock -n 8
id=$1
code=src
if [[ -f post/diagnose.py ]];then code=post;fi
export PYTHONPATH="$PWD/src"
trap 'rc=$?; echo "$rc" >"ops/post.$id.rc"' EXIT
while [[ ! -e ops/main.$id.rc ]];do sleep 30;done
test "$(cat "ops/main.$id.rc")" = 0
test -e frozen/diag.ok
test -z "$("$PY" src/plan.py remaining)"
"$PY" "$code"/diagnose.py results frozen
"$PY" "$code"/bounds.py results
"$PY" "$code"/audit.py results
"$PY" finish.py results
cp ops/monitor.jsonl results/monitor.jsonl
cp ops/queue.log results/queue.log
(cd results; find . -type f ! -name SHA256SUMS -print0|LC_ALL=C sort -z|xargs -0 sha256sum >SHA256SUMS; sha256sum -c SHA256SUMS >../ops/archive.check)
tar -czf "ops/public-$id.tgz" results
sha256sum "ops/public-$id.tgz" >"ops/public-$id.sha"
echo READY
