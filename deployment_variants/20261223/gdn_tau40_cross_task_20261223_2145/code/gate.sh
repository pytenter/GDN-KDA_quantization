#!/bin/bash
set -euo pipefail
umask 077
ROOT=$(cd "$(dirname "$0")"/.. && pwd)
cd "$ROOT"
source "$(cat ops/origin)"/base.sh
cd "$ROOT"
exec 6>ops/gate.lock
flock -n 6 || exit 70
while [[ ! -f ops/qual.rc ]];do
 tmux has-session -t '=x446q' || exit 71
 sleep 10
done
test "$(cat ops/qual.rc)" = 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -B code/audit.py
"$PY" -B - <<'PY'
from pathlib import Path
import json,hashlib
d={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path('code').iterdir()) if p.is_file()}
f=Path('checks/runner.json')
if f.exists():assert json.loads(f.read_text())==d
else:f.write_text(json.dumps(d,indent=2)+'\n')
PY
test ! -f DONE.json
tmux new-session -d -s x446main "cd $ROOT && bash code/execute.sh >> ops/master.log 2>&1"
