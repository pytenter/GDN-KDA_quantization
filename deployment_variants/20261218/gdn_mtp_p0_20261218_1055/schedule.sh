#!/bin/bash
set -eu
tmux new-session -d -s "prep-$2" "bash tools/waitjob.sh $* >prep-$2.log 2>&1;echo \$? >prep-$2.rc"
