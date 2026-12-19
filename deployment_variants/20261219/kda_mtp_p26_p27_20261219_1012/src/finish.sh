#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
. private/env
export CUDA_VISIBLE_DEVICES= RESULTS=results PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
t=$1
test ! -e ops/$t.control
exec 7>ops/controller.outer
flock -n 7
trap 'rc=$?; echo "$rc" >ops/$t.rc; exit "$rc"' EXIT
"$PY" -uB src/watch.py "ops/$t.rc" >"ops/$t.system.jsonl" 2>&1 &
"$PY" -uB src/supervise.py "$2" "$3" >"ops/$t.control" 2>&1
