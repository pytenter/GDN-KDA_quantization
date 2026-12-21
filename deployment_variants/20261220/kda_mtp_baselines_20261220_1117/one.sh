#!/bin/bash
export SLOT="$1";shift
source env.sh
if test "$2" = A1;then export P26_ROUTE=ar P26_SPLITS=0;fi
exec bash src/single.sh "$@"
