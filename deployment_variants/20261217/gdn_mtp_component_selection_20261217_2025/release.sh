#!/bin/bash
set -euo pipefail
v=$1
cd "$B/$v"
test -e frozen.sha256
export COPYFILE_DISABLE=1
tar --format ustar -czf - . |ssh -o BatchMode=yes -o StrictHostKeyChecking=yes "${GDN_SSH_HOST:?set an SSH alias}" "
 set -euo pipefail
 umask 077
 cd $J
 mkdir '$v'
 cd '$v'
 tar -mzxf -
 sha256sum --quiet -c frozen.sha256
 cp ../$2/trained/selected.pt .
 mkdir cache
 cp -a ../in1/cache/0 cache/
 cp -a ../$3/cache/1 cache/
 test \$(sha256sum selected.pt |cut -d' ' -f1) = $(python3 -c "import json;print(json.load(open('fit.json'))['selected']['sha256'])")
 tmux new-session -d -s sel$v 'umask 077; python3 -Bu controller.py >>control.log 2>&1;echo \$? >>control.rc'
"
