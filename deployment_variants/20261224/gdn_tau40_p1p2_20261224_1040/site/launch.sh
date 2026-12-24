#!/bin/bash
set -euo pipefail
umask 077
source "$(dirname "$0")/env.sh"
exec 6>"$RUNROOT/site/instance.lock"
flock -n 6 || exit 70
test ! -f "$RUNROOT/delivery.sha256" || exit 0
for i in 0 1; do
 flock -n "/tmp/gdn-replay-long-gpu$i.lock" true
 test "$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
done
"$PY" -B - <<'PY'
from pathlib import Path
import socket,os,json,time,sys,subprocess
assert Path(sys.executable).resolve()==Path(os.environ['PY']).resolve()
assert not sys.flags.optimize
for port in (48542,48543,48690,48691):
 with socket.socket() as s:s.bind(('127.0.0.1',port))
d=Path('site/hardware.private.json')
assert json.loads(d.read_bytes())['devices']==subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()
print('ports and devices matched',flush=True)
PY
date -Is >>"$RUNROOT/site/starts"
"$PY" -B site/monitor.py >>"$RUNROOT/heartbeat.jsonl" 2>&1 &
mon=$!
trap 'rc=$?; kill "$mon" 2>/dev/null || :; wait "$mon" 2>/dev/null || :; "$PY" -B site/monitor.py --once >>heartbeat.jsonl || :; echo "$rc" >site/last.rc; date -Is >>site/exits' EXIT
bash "$KIT/run_all.sh" >>"$RUNROOT/controller.log" 2>&1
