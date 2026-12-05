#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
prior=$(cd "${1:?prior SPEED-Bench run}" && pwd -P)
prior_f=$(cd "${2:?prior completed formal F attempt}" && pwd -P)
ordinary=$(cd "${3:?previous paired FP32 and LeapQuant run}" && pwd -P)
run=$(mkdir "${4:?new benchmark run directory}" && cd "$4" && pwd -P)
test "$(cat "$prior_f/exit.code")" = 0
cmp -s "$ordinary/source/target.py" "$here/speedbench_overlay/ordinary_target.py"
cp -a "$prior/source" "$run/"
ln -s "$prior/prompts.jsonl" "$run/prompts.jsonl"
ln -s "$prior/dataset.json" "$run/dataset.json"
cp "$prior_f/manifest.json" "$run/prior_F_manifest.json"
cp "$here"/speedbench_overlay/*.py "$run/source/"
cp "$here/../kda_w16_readout/leap_readout.py" "$run/source/"
cp "$here/run_direct.py" "$run/source/"
cp "$here/launch.sh" "$here/fixed_prompts.json" "$run/"
printf '%s\n' "$run"
