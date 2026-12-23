#!/bin/bash
set -euo pipefail
source ./base.sh
exec 5>ops/supervise.lock
flock -n 5 || exit 72
test ! -s COMPLETE.json || exit 0
while tmux has-session -t =q512train 2>/dev/null;do sleep 10;done
grep -q ^TRAINED ops/train.log
test -s fit/trained/summary.json
"$PY" -B bind512.py
"$PY" -Bu audit512.py
if test -s export512.py;then "$PY" -Bu export512.py;fi
