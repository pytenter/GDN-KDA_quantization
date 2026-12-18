#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"/..
n=$1;d=$2;shift 2
cd "$n"
test ! -e driver.log
sha256sum --quiet -c frozen.sha256
test "$d" = "$(python3 -c 'import json;print(json.load(open("p0.json"))["device"])')"
tmux new-session -d -s "p0-$n" "bash queue.sh $d $* >driver.log 2>&1;echo \$? >driver.rc"
