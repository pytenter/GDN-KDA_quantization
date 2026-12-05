#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
exec 8>"$root/finalize.lock"
flock -n 8
until [[ -f owners/gpu0/exit.code && -f owners/gpu1/exit.code ]]; do
  for slot in 0 1; do
    test ! -f owners/gpu"$slot"/exit.code || test "$(cat owners/gpu"$slot"/exit.code)" = 0
  done
  sleep 45
done
exec env CUDA_VISIBLE_DEVICES='' python3 -B "$root/source/finalize.py"
