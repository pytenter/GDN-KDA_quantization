#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 P2_NUMERIC=aligned P26_ROUTE=new P26_SPLITS=16
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
exec 6>ops/p32.lock
flock -n 6
tag=$1
case "$2" in trace32|paired32|combo32) ;; *) exit 2;; esac
test ! -e "ops/$tag"
trap 'rc=$?; echo "$rc" > "ops/$tag.rc"' EXIT
bash src/single.sh "$tag" B "$2"
test "$(cat "ops/$tag/exit.rc")" = 0
test -e "ops/$tag/pass.json"
