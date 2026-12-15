#!/bin/bash
set -euo pipefail
export DEVICE=$1
source "$(dirname "$0")/env.sh"
tag=$2; mode=$3; shift 3
folder=results/$tag
exec 9>"${GDN_LOCK_DIR:-/tmp}/gdn-replay-long-gpu$DEVICE.lock"
flock -n 9 || exit 72
test "$(nvidia-smi -i "$DEVICE" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 256
if [ -e ops/"$tag".exit ]; then mv ops/"$tag".exit ops/"$tag".exit.$(date -u +%s); fi
date -u +%FT%TZ >>ops/"$tag".start
log=logs/$tag-$(date -u +%s)
sha256sum src/*.py src/*.sh >"$log".sha
echo "$log" > ops/"$tag".log
trap 'rc=$?;echo "$rc" >ops/"$tag".exit;date -u +%FT%TZ >>ops/"$tag".end' EXIT
"$python" -B -u "src/${RUNNER:-collect4}.py" "$folder" --suite "$mode" "$@" >"$log" 2>&1
test -s "$folder/complete.json"
