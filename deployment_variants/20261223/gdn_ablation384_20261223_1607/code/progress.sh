#!/bin/bash
set -eu
export ROOT=$(cd "$(dirname "$0")"/.. && pwd)
source "$(cat "$ROOT/ops/origin")"/base.sh
cd "$ROOT"
date -u +%FT%TZ
tail -4 ops/timeline
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm --format=csv,noheader
for i in 0 1;do
 f=$(ls -t ops/*-*$i-*.log|head -1)
 tail -1 "$f" |tr '\r' '\n' |tail -1|cut -c1-110
done
if test -s ops/auto.log;then tail -2 ops/auto.log|cut -c1-120;fi
if test -d 9B/out/formal0 || test -d 9B/out/formal1;then "$PY" -B code/status.py; fi
