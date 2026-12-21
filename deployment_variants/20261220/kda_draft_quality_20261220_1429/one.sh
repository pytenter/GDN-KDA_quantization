#!/usr/bin/env bash
set -euo pipefail
export SLOT=0
source runtime.sh
export QHEAD=$1
shift
export QSTORE=/dev/shm/$(basename "$PWD")
mkdir -p "$QSTORE"
case "$QHEAD" in
  AR) export P26_ROUTE=ar P26_SPLITS=0; test "$2" = A1;;
  A) test "$2" = B;;
  B|C) export P2_DRAFT="$PWD/models/$QHEAD";test "$2" = B;;
  D) test "$2" = UB;;
  *) exit 2;;
esac
exec bash src/single.sh "$@"
