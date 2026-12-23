#!/usr/bin/env bash
# Isolated non-publishing deployment. Works with the existing authorized private trees.
set -euo pipefail
umask 077
D=$(cd "$(dirname "$0")" && pwd)
: "${LAST:?private 224 deployment}" "${W:?new isolated work dir}" "${X:?prior component selection directory with tr3 and fit2}"
[[ "$LAST" = /* && "$W" = /* && "$X" = /* && "$LAST" != "$W" ]]
for tag in q512train q512server q512watch;do
 if tmux has-session -t "=$tag" 2>/dev/null;then echo "$tag active, inspect progress first";exit 42;fi
done
if [[ "$1" == new ]];then
 DEST="$W"
 . "$LAST/base.sh"
 export LAST="$W" W="$DEST"
 mkdir "$W";cd "$W"
 for n in A O M PY V LAST W X;do printf 'export %s=%q\n' "$n" "${!n}";done >base.sh
 echo 'set -eu; umask 077;cd "$W"' >>base.sh
 mkdir -p cache ops plans out collect/{cache,ops,plans,out} fit/cache
 cp -R "$LAST"/{src,questions.json,input-tokens.json,new-test.json,folds.json,fingerprint4.json,shard_check.json,binding32.json} .
 cp "$D"/*.py "$D"/{supervise.sh,train.sh,execute.sh,DRIFT.md} .
 cp -R "$D/../../../results/$(basename "$D")/plan" .
 (cd plan && sha256sum --quiet -c CHECKSUMS.sha256)
 cp "$A"/two.json config.json
 cp -R src collect/
 cp "$LAST"/{execute.sh,config.json} collect/
 cp "$X"/fit2/{training_price.json,p1_kernel.py} fit/
 "$PY" -B checkmodel.py >ops/checklog 2>&1
 "$PY" -B setup_collect.py
 "$PY" -B bind512.py --audit
 "$PY" -B adapt512.py
 for n in 0 1;do
   flock -n "/tmp/gdn-replay-long-gpu$n.lock" true
   test "$(nvidia-smi -i "$n" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
 done
elif [[ "$1" == resume ]];then
 cd "$W";. ./base.sh
 if test -e COMPLETE.json;then "$PY" -Bu export512.py;exit 0;fi
 if find out -name '*.divergence.json'|grep -q .;then echo 'audit A1 mismatch before proceeding';exit 50;fi
else echo 'new|resume';exit 2;fi
if ! grep -qs ^TRAINED ops/train.log;then
 tmux new-session -d -s q512train -c "$W" 'bash train.sh >>ops/train.log 2>&1'
fi
tmux new-session -d -s q512server -c "$W" 'bash supervise.sh >>ops/driver.log 2>&1'
tmux new-session -d -s q512watch -c "$W" '. ./base.sh; "$PY" -Bu progress512.py >>ops/status.jsonl 2>>ops/status.err'
