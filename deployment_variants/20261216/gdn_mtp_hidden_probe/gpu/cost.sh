#!/bin/bash
set -euo pipefail
cd "${DEST:?path to GPU run}"
test -e qb/complete.json
test -s cost_inputs/shadow.json
test ! -e cost
sha256sum cost_inputs/* > logs/cost-params.sha256
bash src/runcost.sh cost cost_inputs/costplan.json 0 1 >logs/cost 2>&1
