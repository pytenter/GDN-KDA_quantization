#!/bin/bash
source "$(dirname "$0")/env.sh"
while ! test -e ops/driver.exit; do
    "$python" -B src/progress3.py --short --save || break
    sleep 300
done
"$python" -B src/progress3.py --short --save
if test -s ops/driver.exit && test "$(cat ops/driver.exit)" = 0; then
    "$python" -B src/ledger3.py final
fi
