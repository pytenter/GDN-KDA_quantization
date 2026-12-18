#!/bin/bash
set -eu
umask 077
while [ ! -s ../in1/speed32-smoke-0-0.rc ];do
 tmux has-session -t =selin1 || exit 1
 sleep 10
done
test "$(cat ../in1/speed32-smoke-0-0.rc)" = 0
for t in speed32-qualify-0-0 speed32-smoke-0-0;do
 (cd ../in1;python3 -B ../pilot/audit.py "$t") >>audit.log 2>&1
done
h=$(sha256sum frozen.sha256|cut -d' ' -f1)
rc=0
bash run.sh pilot 0 cost 0 "$h" > pilot.log 2>&1 || rc=$?
echo "$rc" > pilot.rc
test "$rc" = 0
python3 -B audit.py pilot >>audit.log 2>&1
