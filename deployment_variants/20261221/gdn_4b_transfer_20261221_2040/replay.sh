#!/usr/bin/env bash
# Run on the authorized host only. No downloads, deletion, or remote publication.
set -euo pipefail
umask 077
: "${W:?new run directory}" "${V:?runtime root}" "${M:?verified Qwen checkpoint}" "${O:?9B formal}" "${PY:?isolated python}"
export W V M O PY
test ! -e "$W" || { echo 'Choose a fresh directory, or resume with continue4.py' >&2; exit 1; }
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W"/{ops,plans,out,src,tmp_verify}
cp "$HERE"/*.py "$HERE"/*.sh "$HERE"/*.json "$W/"
cp -R "$HERE/history" "$W/"
cp "$O"/src/*.py "$W/src/"
cp "$HERE"/src/*.py "$W/src/"
cp "$O/config.json" "$W/"
cd "$W"
echo "0ed9f44a08621bc20a589ca5521244a780679d89506c2ef98cec6459ffe522d1  config.json" |sha256sum -c -
RESULTS="$HERE/../../../results/gdn_4b_transfer_20261221_2040"
cp "$RESULTS/data/questions.json" "$W/questions.json"
"$PY" -B - "$RESULTS/data/runs.json" <<'SRC'
from pathlib import Path
import json,sys,hashlib
run=json.load(open(sys.argv[1]))['p3cost0']
for name,digest in run['source'].items():
 if name.startswith('src/'):
  assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest,name
SRC
"$PY" -B fingerprint4.py
"$PY" -B - <<'PY'
from jobs4 import *
for k,info in rd('fingerprint4.json')['files'].items():
 with open(Path(os.environ['M'])/k,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==info['sha256']
PY
"$PY" -B prep4.py
"$PY" -B - "$RESULTS/data/questions.json" <<'PYQ'
import json,sys
assert json.load(open('questions.json'))==json.load(open(sys.argv[1]))
PYQ
cp trim.json tmp_verify/
(cd tmp_verify; "$PY" -B ../verifyorig.py)
cmp input-tokens.json tmp_verify/input-tokens.json
"$PY" -B - <<'PY'
from jobs4 import *
f=rd(os.environ['O']+'/folds.json')
dump('folds.json',{k:f[k] for k in Q})
PY
"$PY" -B -u jobs4.py 0 qual2 >ops/preg0.txt 2>&1 & p0=$!
"$PY" -B -u jobs4.py 1 qual2 >ops/preg1.txt 2>&1 & p1=$!
wait "$p0";wait "$p1"
sed 's/qual4spec/qual2spec/g' guardcheck.sh > oneregression.sh
bash oneregression.sh
"$PY" -B -u auto4.py qual2ar qual2spec
"$PY" -B -u continue4.py p2fork p3cost
"$PY" -B export4.py 4 p2fork p3cost
"$PY" -B binding4.py
cp shard_check.json trim.json release4/

"$PY" -B ledger4.py
