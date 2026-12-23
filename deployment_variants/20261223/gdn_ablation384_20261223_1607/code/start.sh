#!/bin/bash
set -eu -o pipefail
umask 077
export ROOT=$(cd "$(dirname "$0")"/.. && pwd)
source "$(cat "$ROOT/ops/origin")"/base.sh
export PRE=$W M4=$M M9=$V/models/Qwen3.5-9B
cd "$ROOT"
model=$1
i=$2
mode=$3
if [ "$model" = 9B ]; then export M="$M9"; else export M="$M4"; fi
sha256sum --quiet -c "$model/checksums"
if [ "$mode" = qual ];then stage=p1check;cap=96; if [ "$model" = 9B ];then cap=64;fi
else
 test -s "checks/gate.json"
 sha256sum --quiet -c checks/sealed
 stage=m1formal;cap=4096
fi
tag=$mode$i
if test -f "$model/out/$tag/complete.json";then exit 0;fi
log=ops/"$model-$tag-$(date +%Y%m%dT%H%M%S).log"
echo "$(date -Is) start $tag $model $log" >>ops/timeline
bash "$model/execute.sh" "$i" "$tag" "$stage" "$cap" frozen.json >"$log" 2>&1 || { r=$?; echo "$(date -Is) ERROR $tag $model $r $log" >>ops/timeline;exit "$r"; }
echo "$(date -Is) done $tag $model" >>ops/timeline
