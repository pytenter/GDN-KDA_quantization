#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export SLOT=0
source runtime.sh
export QSTORE=/dev/shm/$(basename "$PWD")
export P26_ROUTE=ar P26_SPLITS=0
case "$1" in
  ar) export QHEAD=AR;block=A1;;
  kv) export QHEAD=D;block=UB;;
  *)exit 2;;
esac
rc=0
bash diag/single.sh "$2" "$block" causal >"ops/$2.outer" 2>&1 || rc=$?
echo "$rc" >"ops/$2.rc";exit "$rc"
