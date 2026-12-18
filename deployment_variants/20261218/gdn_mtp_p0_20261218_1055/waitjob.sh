#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
prev=$1; shift
while ! test -s "$prev/driver.rc";do sleep 5;done
sleep 4
bash tools/start.sh "$@"
