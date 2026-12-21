#!/bin/bash
set -euo pipefail
umask 077
export EX=$(cd "$(dirname "$0")";pwd)
export NX=$(dirname "$EX")/kda_r8_p43_p44_20261221_1515
cd "$EX"
case $1 in
  start|resume)
  if tmux has-session -t "=diag-$(basename "$EX")" 2>/dev/null;then echo "already running";exit 0;fi
  tmux new-session -d -s "diag-$(basename "$EX")" "cd '$EX'; bash run7.sh worker >>logs/timeline.log 2>&1";;
  status) date; tail -8 logs/timeline.log; ls probe/receipts|wc -l;;
  cpu)
   source "$NX/env4.sh";cd "$EX"
   export PYTHONPATH="$NX:$PYTHONPATH" CUDA_VISIBLE_DEVICES=''
   taskset -c 107 nice -n 17 "$PY" -uB sensitivity.py;;
  worker)
   echo "$(date -u) WAIT BOTH CARDS — no CUDA initialization"
   while ! test -s "$NX/ops/gpu_done.json" || ! test -s "$NX/naturalA/closed.json" || ! test -s "$NX/naturalB/closed.json";do sleep 45;done
   sha256sum -c pre/parent.sha
   source "$EX/env4.sh"
   "$PY" -B - <<'PY'
import os,pathlib,json
p=pathlib.Path(os.environ['NX'])
for r in ['naturalA','naturalB']:
 assert json.loads((p/r/'closed.json').read_text())['rc']==0 and len(list((p/r/'receipts').glob('*.json')))==864
PY
   slot=$( "$PY" -B -c "import subprocess,json;print(subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines().index(json.load(open('manifest.json'))['cards']['A']))")
   mkdir -p "probe/cache/$slot"
   if ! test -e "probe/cache/$slot/triton";then cp -a "$NX/naturalA/cache/$slot/triton" "probe/cache/$slot/triton";fi
   echo "$(date -u) start separate matched GPU diagnostics"
   "$PY" -uB diag_driver.py
   "$PY" -uB evaluate7.py
   echo "$(date -u) diagnostics complete";;
  verify) source "$EX/env4.sh"; "$PY" -uB evaluate7.py;;
esac
