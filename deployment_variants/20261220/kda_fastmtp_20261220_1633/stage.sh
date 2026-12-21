#!/usr/bin/env bash
set -euo pipefail
source base.sh
export QHEAD=$1
shift
case "$QHEAD" in
 AR) export P26_ROUTE=ar P26_SPLITS=0; test "$2" = A1;;
 A) export P26_ROUTE=split16 P26_SPLITS=16;test "$2" = B;;
 S1|R4) export P2_DRAFT="$PWD/models/$QHEAD" P26_ROUTE=split16 P26_SPLITS=16;test "$2" = B;;
 *) exit 2;;
esac
exec bash src/single.sh "$@"
