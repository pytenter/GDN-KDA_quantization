#!/bin/bash
set -euo pipefail
umask 077
ROOT=$PWD
FIRST=$(cat ops/first)
exec 6>ops/deliver.lock
flock -n 6 || exit 70
trap 'rc=$?; echo "$rc" > ops/deliver.rc; date -Is' EXIT
# Hold only the delivery lock. Never compete with the running model workers.
while tmux has-session -t '=x446rep2' 2>/dev/null;do sleep 20;done
test "$(cat ops/repeat.rc)" = 0
test -s comparison/replication.json
source "$(cat ops/origin)"/base.sh
cd "$ROOT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
T="$ROOT/review"
mkdir -p "$T/analysis" "$T/output/pdf" "$T/source"
cp -p ops/review/* "$T/source/"
cp -p ops/replicate.py "$T/source/"
cp -p ops/review/comparison.tex "$T/output/pdf"
cp -p checks/identity.json "$T/analysis/"
for x in first repeat;do
 src="$FIRST"; if [[ "$x" == repeat ]];then src="$ROOT";fi
 (cd "$src"; bash code/archive.sh)
 mkdir -p "$T/$x"
 cp -r "$src"/public "$T/$x/"
 "$PY" -B ops/review/against_cv.py "$T/$x/public" "$T/$x"
 "$PY" -B ops/review/audit_rank.py "$T/$x/public" "$T/$x" >"$T/$x/audit.txt"
 (cd "$src"; "$PY" -B "$ROOT/ops/review/trace_check.py") >"$T/$x/trace_check.json"
 "$PY" -B "$T/$x/public/independent.py" "$T/$x/public" >"$T/$x/local_check.json"
done
"$PY" -B ops/replicate.py "$T/first/public" "$T/repeat/public" "$T/analysis"
for filename in effects_both.csv paired_requests.csv replication.json;do cmp comparison/"$filename" "$T/analysis/$filename";done
"$PY" -B ops/review/review.py "$T"
"$PY" -B ops/review/paper.py "$T"
(cd "$T";find . -type f ! -name MANIFEST.sha256 -print0 |sort -z|xargs -0 sha256sum >MANIFEST.sha256; sha256sum -c --quiet MANIFEST.sha256)
echo 'DELIVERY CHECKS PASSED'
