#!/usr/bin/env bash
# Manual use in the authorized environment only. No download, 9B inference or training.
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd)
P=$(cd "$D/../../../results/$(basename "$D")" && pwd)
: "${A:?previous 4B run}" "${O:?P1 formal}" "${M:?model}" "${PY:?python}" "${V:?shared environment}" "${W:?private destination}"
export A O M PY V W
for n in A O M PY V W;do [[ "${!n}" == /* ]] || exit 40;done
for tag in q32super q32pre0 q32pre1 q32progress q32export; do
 if tmux has-session -t "=$tag" 2>/dev/null; then echo "$tag is active. Check progress, do not relaunch.";exit 41;fi
done
if [[ "${1:-}" == new ]]; then
 (cd "$P/plan"; python3 -B check_plan.py; sha256sum --quiet -c plan.sha256)
 mkdir "$W"
 cd "$W"
 mkdir ops out plans cache history release
 cp -R "$P/plan" .
 cp plan/commit.txt .
 cp "$D"/*.py "$D"/*.sh .
 cp -R "$A/src" .
 cp "$A"/{fingerprint4.json,price9.json,config.json} .
 cp "$A/history/align_attention_orig.py" history/
 "$PY" -B checkmodel.py >ops/weight.log
 "$PY" -B prep32.py >ops/prep.log
 "$PY" -B adapt.py
 cmp src/online3.py "$D/src/online3.py"
 bash regress32.sh >ops/shard.log 2>&1
elif [[ "${1:-}" == resume ]]; then
 cd "$W"
 if test -s COMPLETE.json;then echo "already complete";exit 0;fi
 cmp src/online3.py "$D/src/online3.py"
 for file in jobs4.py auto32.py execute.sh launch32.py;do cmp "$file" "$D/$file";done
 if find out -name '*.divergence.json'|grep -q .;then echo "divergence needs audit";exit 42;fi
else echo 'Usage: bash replay.sh new|resume';exit 43;fi
# Check both logical GPU assignments and the exclusive process locks.
for i in 0 1;do
 flock -n "/tmp/gdn-replay-long-gpu$i.lock" true
 test "$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
done
for n in A O M PY V W;do printf 'export %s=%q\n' "$n" "${!n}";done >base.sh
printf 'set -eu;umask 077;cd "$W"\n' >>base.sh
for i in 0 1;do
 if ! test -s ops/presp$i.done;then tmux new-session -d -c "$W" -s "q32pre$i" ". ./base.sh;\$PY -Bu launch32.py $i >>ops/pre$i.txt 2>&1";fi
done
tmux new-session -d -c "$W" -s q32progress '. ./base.sh; "$PY" -Bu progress32.py >>ops/progress.jsonl 2>>ops/progress.err'
tmux new-session -d -c "$W" -s q32super '. ./base.sh; "$PY" -Bu auto32.py >>ops/all.log 2>&1'
tmux new-session -d -c "$W" -s q32export '. ./base.sh; bash finalize.sh >>ops/export.log 2>&1; "$PY" -B ringcheck.py'
