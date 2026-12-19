#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
tag=$1
case "$2" in
  replay) mode=opt; band=32K;;
  32K) mode=closed;band=32K;test -e frozen/replay.pass;;
  8K) mode=closed;band=8K;test -e frozen/online32.pass;;
  *) exit 2;;
esac
test ! -e "ops/$tag"
test ! -e "ops/$tag.rc"
test ! -e "ops/$tag.log"
tmux new-session -d -s "kda-p32d-$tag" "cd '$PWD' && BAND=$band bash run.sh '$tag' '$mode' >ops/$tag.log 2>&1"
