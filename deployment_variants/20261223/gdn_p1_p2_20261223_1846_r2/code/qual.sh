#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/..
exec 5>"ops/$1.qual$2.lock"
flock 5
for m in 9B 4B; do
 for j in 1 2 3;do 
  if bash code/engine.sh "$1" "$m" "$2" qual;then break;fi
  if [ "$j" = 3 ];then exit 71;fi
  sleep 25
 done
done
