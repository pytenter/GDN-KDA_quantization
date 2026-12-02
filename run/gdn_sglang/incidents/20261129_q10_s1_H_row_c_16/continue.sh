#!/usr/bin/env bash
set -euo pipefail
incident=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$incident/../../../.."
exec 9>>run/gdn.gpu.lock
flock -n 9 || { echo 'GDN is already claimed' >&2; exit 1; }
test -s "$incident/incident.json"
test -s "$incident/original_panel.log"
test ! -e run/gdn_sglang/endpoints/formal/aime26_10/1/H_row_c_16/validated.json

# These are the remaining original jobs, in their prescribed order. The failed
# unit is investigated in its own namespace and is never scored by this script.
bash gdn_sglang.sh formal --questions 10 --seeds 1 --methods FP
if [[ ! -s "$incident/diagnostic/outcome.json" ]]; then
    # The symlink runs the frozen launcher/environment in the diagnostic directory.
    # Its local Python entry point loads the original runner with observational hooks.
    (cd "$incident/diagnostic" && bash gdn_sglang.sh formal) >>"$incident/diagnostic.log" 2>&1
fi
bash gdn_sglang.sh formal --questions 10 --seeds 1 --methods I8 H_col_random11939 H_row_c_random11939 DAMP16
bash gdn_sglang.sh formal --questions {11..30} --seeds 1
bash gdn_sglang.sh formal --seeds 2
echo 'Independent units finished. The original failed unit requires separate review.'
