#!/usr/bin/env bash
set -euo pipefail;umask 077
cd "$(dirname "$0")/.."
exec 7>ops/eta.lock
flock -n 7 || exit 0
[[ "$CUDA_VISIBLE_DEVICES" == "$P01_UUID" && "$P01_UUID" == GPU-* ]]
while true;do
  date -Iseconds
  if test -f DONE.json;then
    python3 -B - <<'PY'
import hashlib,json,pathlib,zipfile
v=json.load(open('DONE.json'))
assert v['verified'] and v['total']==704 and v['formal']==576 and v['primary_pairs']==192
p=pathlib.Path('P01_GPU0_Results.zip')
assert v['zip_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
with zipfile.ZipFile(p)as z:
 assert z.testzip() is None
 assert hashlib.sha256(z.read('P01_GPU0_Results/REPORT.md')).hexdigest()==v['report']
print('verified',v['total'],v['zip_sha256'])
PY
    echo VERIFIED >ops/background.status;break
  fi
  if test -s ops/driver.rc || flock -n ops/p01.lock true;then
    echo PRESERVED_FOR_REVIEW >ops/background.status;break
  fi
  echo RUNNING >ops/background.status
  python3 -B ops/estimate.py
  sleep 300
done
