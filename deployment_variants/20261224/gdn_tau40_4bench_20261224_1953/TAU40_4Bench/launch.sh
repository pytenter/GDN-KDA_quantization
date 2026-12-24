#!/usr/bin/env bash
# Launch on the authorized host itself. A separate socket keeps the current shell environment.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export REPO="${REPO:-$PWD/upstream}"
: "$RUN" "$AB4_PY" "$PREVIOUS" "$CT_ORIGIN" "$REPO"
[[ "$RUN" == /* && "$RUN" != */ ]]
mkdir -p "$(dirname "$RUN")"
command -v tmux >/dev/null
key=$(printf '%s' "$RUN" | sha256sum | cut -c1-14)
socket="tau40-$key"
if tmux -L "$socket" has-session -t run 2>/dev/null; then
  printf 'Already running. Check %s/status.json\n' "$RUN"
  exit 0
fi
if [[ -e "$RUN" && "$#" -eq 0 ]]; then echo "Existing run. Inspect status, then --resume if needed.";exit 2;fi
if [[ "$#" -gt 0 ]];then [[ "$#" -eq 1 && "$1" == '--resume' ]];fi
printf -v cmd '%q ' bash "$PWD/run_all.sh" "$@"
printf -v log '%q' "$RUN.driver.log"
tmux -L "$socket" new-session -d -s run -c "$PWD" "$cmd >> $log 2>&1"
printf 'Dispatched only. Verify startup via %s.driver.log, then %s/status.json. Socket %s\n' "$RUN" "$RUN" "$socket"
