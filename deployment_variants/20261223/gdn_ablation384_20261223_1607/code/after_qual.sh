#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
while tmux has-session -t abl384q0 2>/dev/null || tmux has-session -t abl384q1 2>/dev/null; do sleep 8;done
test -s 4B/out/qual0/complete.json && test -s 4B/out/qual1/complete.json || exit 71
bash code/start.sh 9B 0 qual & x=$!
bash code/start.sh 9B 1 qual & y=$!
r=0
wait $x || r=$?
wait $y || r=$?
test "$r" = 0
bash code/dispatch.sh
