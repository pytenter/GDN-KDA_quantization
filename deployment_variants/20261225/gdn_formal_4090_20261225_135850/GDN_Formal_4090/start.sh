#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${PREVIOUS:?r2}" "${AB4_PY:?Python path}" "${RUN:?new run dir}"
[[ -x "$AB4_PY" && "$RUN" = /* && "$RUN" != */ && "$PREVIOUS" = /* ]]
export RUN PREVIOUS AB4_PY CT_ORIGIN="${CT_ORIGIN:-$(cat "$PREVIOUS/ops/origin")}"
case "$*" in
 "")
  [[ ! -e "$RUN" ]] || { echo 'Existing path. Inspect the ledger before --resume.'; exit 2; }
  bash run_all.sh --prepare-only "$@";;
 --resume)
  [[ -d "$RUN" ]]
  if [[ -e "$RUN/DONE.json" ]];then exec "$AB4_PY" -B score.py "$RUN"; fi;;
 *) echo 'bash start.sh [--resume]';exit 2;;
esac
if command -v tmux >/dev/null; then exec bash launch.sh --resume; fi
nohup setsid bash "$PWD/run_all.sh" --resume >>"$RUN.driver.log" 2>&1 </dev/null &
echo "Dispatched only, PID $!, inspect $RUN.driver.log"
