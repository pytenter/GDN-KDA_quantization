#!/usr/bin/env bash
set -euo pipefail
source base.sh
export QHEAD=$1
shift
case "$QHEAD" in
 old_R4|R[234568]_b??_lr*) export P2_DRAFT="$PWD/models/$QHEAD" P26_ROUTE=split16 P26_SPLITS=16;test "$2" = B;;
 *) exit 2;;
esac
test -r "$P2_DRAFT/model-mtp.safetensors"
exec bash src/single.sh "$@"
