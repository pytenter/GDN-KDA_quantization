#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env4.sh
case "$1" in
 observers)
  for job in parent4 watch4;do
   name="$(basename "$E4")_$job"
   tmux has-session -t "$name" 2>/dev/null || tmux new-session -d -s "$name" "cd '$E4'; source env4.sh; '$PY' -uB $job.py >>logs/$job.log 2>&1"
  done;;
 start|resume)
  tmux new-session -d -s "$([ ! -f manifest.json ] && echo prep || basename "$E4")" "cd '$E4'; bash p4.sh worker >>logs/driver.log 2>&1";;
 worker) exec "$PY" -uB driver.py;;
 status) "$PY" -B driver.py status;;
 verify) exec "$PY" -B independent4.py;;
 *) exit 2;;
esac
