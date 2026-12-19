#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
prev=$1; next=$2; kind=$3
while ! test -e "ops/$prev.rc"; do sleep 10; done
test "$(cat "ops/$prev.rc")" = 0
test "$(cat "ops/$prev/exit.rc")" = 0
test -s "ops/$prev/pass.json"
test ! -e "ops/$next"
case "$kind" in
probe) cp -p probe/*.py src/;;
opt) cp -p optimized/*.py src/;;
closed) test -s frozen/eligible.json;;
*) exit 2;;
esac
bash deploy.sh "$next" "$kind"
