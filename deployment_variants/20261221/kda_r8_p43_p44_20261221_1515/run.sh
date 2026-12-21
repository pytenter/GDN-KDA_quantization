#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env4.sh
name=$(basename "$E4")
case "$1" in
 start|resume)
   if tmux has-session -t "=$name" 2>/dev/null; then echo 'Driver running'; exit 0; fi
   if ! flock -n ops/driver.lock true; then echo 'Driver lock held'; exit 0; fi
   if [[ ! -f manifest.json ]]; then
     "$PY" -B -c 'from kda_r8_one_read import private,OLD; from lib4 import D;private(D.parent/OLD)' >pre/cpu.log
     "$PY" -B prepare.py price cal panel gateB naturalA naturalB
   fi
   if ! tmux has-session -t "=$name-uuid" 2>/dev/null; then
      tmux new-session -d -s "$name-uuid" "cd '$E4'; source env4.sh; '$PY' -uB parent4.py >>logs/parent.log 2>&1"
   fi
   tmux new-session -d -s "$name" "cd '$E4'; bash run.sh worker >>logs/driver.log 2>&1"
   ;;
 worker) exec "$PY" -uB driver.py;;
 status) "$PY" -B driver.py status; tail -n 8 logs/driver.log;;
 verify|report) "$PY" -B finish.py "$1";;
 *) exit 1;;
esac
