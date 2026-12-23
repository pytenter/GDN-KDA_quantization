#!/bin/bash
set -euo pipefail
umask 077
export BATCH_ROOT=$(cd "$(dirname "$0")"/.. && pwd)
source "$(cat "$BATCH_ROOT/ops/origin")"/base.sh
cd "$BATCH_ROOT"
export P12_PHASE=$1 P12_RUN=$(basename "$BATCH_ROOT") P12_DIGEST=$(cat ops/protocol)
model=$2; i=$3; mode=$4
w="deploy/$1/$2"; tag=$mode$i
if [[ "$1" = P2 ]];then
 "$PY" -B -c 'import json,hashlib;from pathlib import Path;d=json.load(open("decision.json"));assert d["run_p2"] and d["selected"]=="TAU40" and d["stats_sha256"]==hashlib.sha256(Path("P1/stats.json").read_bytes()).hexdigest() and Path("P1/COMPLETE.json").is_file()'
fi
if [ "$model" = 9B ];then export M="$V/models/Qwen3.5-9B";fi
sha256sum --quiet -c "$w/checksums"
# Reuse compiled Triton objects only, never requests or CUDA graphs.
if [[ "$mode" == qual && ! -d "$w/cache/$i/triton" ]]; then
 origin="${BATCH_ROOT%_r2}/deploy/P1/$model/cache/$i/triton"
 if [[ "$1" == P2 ]];then origin="$BATCH_ROOT/deploy/P1/$model/cache/$i/triton"; fi
 if [[ -d "$origin" ]] && [[ "$origin" != "$w/cache/$i/triton" ]];then
   mkdir -p "$w/cache/$i"; cp -a "$origin" "$w/cache/$i/triton"
 fi
fi
if [[ "$mode" = qual ]];then
 stage=p1check; cap=96; if [ "$model" = 9B ];then cap=64;fi
else
 test -s "checks/$1.gate"
 stage=m1formal; cap=4096
fi
test ! -e "$w/out/$tag/complete.json" || exit 0
log=ops/"$1-$model-$tag-$(date +%Y%m%dT%H%M%S).log"
echo "$(date +%s) start $1 $tag $model $log" >>ops/timeline
bash "$w/execute.sh" "$i" "$tag" "$stage" "$cap" frozen.json >"$log" 2>&1 || { r=$?; echo "$(date +%s) ERROR $1 $tag $model $r $log" >>ops/timeline;exit "$r"; }
echo "$(date +%s) done $1 $tag $model $log" >>ops/timeline
