#!/bin/bash
set -eu
prev=$1;d=$2;label=$3;fix=$4
while ! test -s "$prev/driver.rc";do sleep 8;done
sleep 4
if [[ "$d" == 0 ]];then
 bash tools/unit.sh "unit$label" "$d" >"unit$label.log" 2>&1 || { echo unit_failure;exit 2; }
fi
bash tools/start.sh "$label" "$d" "$fix" diag x a
