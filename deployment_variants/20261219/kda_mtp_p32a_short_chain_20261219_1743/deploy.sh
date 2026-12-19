#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
tag=$1
mode=$2
test ! -e "ops/$tag"
test ! -e "ops/$tag.rc"
tmux new-session -d -s "kda-p32a-$tag" "cd '$PWD' && bash run.sh '$tag' '$mode' >ops/$tag.log 2>&1"
