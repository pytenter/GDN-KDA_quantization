#!/bin/bash
# This CPU-only observer never starts, edits or stops GPU jobs.
set -euo pipefail
umask 077
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=$(pwd -P)
id=$(basename "$(dirname "$base")")
v=${1:-main1}
n="$base/deployment_variants/20261217/$id"
a="$base/results/$id"
b="$base/run/$id"
w="$b/$v"
exec 8>"$base/observer.lock"
flock -n 8 || exit 72
test ! -f "$base/verified.json"
sha256sum --quiet -c inputs.sha256
while :; do
  date -u
  python3 -B "$n/status.py" "$w"
  if test -s "$w/control.rc"; then
    test "$(tail -1 "$w/control.rc")" = 0 || { echo 'Controller failed. Preserve evidence and inspect journal before recovery.';exit 3; }
    break
  fi
  if tail -4 "$w/journal.jsonl" | grep -q '"event": "failed"'; then tail -4 "$w/journal.jsonl"; fi
  sleep 180
done
test -s "$w/all_complete.json"
(cd "$w"; sha256sum --quiet -c frozen.sha256)
python3 - "$w" <<'PY'
from pathlib import Path
import json,hashlib,sys
w=Path(sys.argv[1])
r=lambda x:json.loads((w/x).read_bytes())
m=r('all_complete.json')
assert m['natural']==2560 and m['protocol']==hashlib.sha256((w/'frozen.sha256').read_bytes()).hexdigest()
assert len(m['verified'])==len(r('tasks.json'))==32
for key,t in r('tasks.json').items():
 c=r('out/'+key+'/checked.json')
 assert c in m['verified'] and c['schedule']==key
 assert r(key+'.rc.json')['code']==0
PY
cd "$n"
python3 -Bu prepare_results.py "$v"
python3 -Bu extract.py "$v"
python3 -Bu analysis.py "$a" "$a/tables"
python3 -Bu report.py "$a"
python3 -Bu package.py "$v"
cp "$a/verification.json" "$base/verified.json.tmp"
mv "$base/verified.json.tmp" "$base/verified.json"
date -u
