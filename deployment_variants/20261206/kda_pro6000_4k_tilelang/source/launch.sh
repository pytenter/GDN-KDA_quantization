#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
source "$root/source/environment.sh"
exec 10>>"$root/campaign.lock"
flock -n 10

tag=${1:-main}
shift $(( $# > 0 ? 1 : 0 ))
if [[ $# == 0 ]]; then
    set -- direct mma tilelang
fi
out="$root/qualification/slots-$tag.json"
runner_flags=()
if [[ "$tag" == qualify ]]; then
    runner_flags+=(--qualification-only)
elif [[ "$tag" == confirmed ]]; then
    runner_flags+=(--modes tilelang)
    if [[ -s "$root/qualification/slots-qualify.json" ]]; then
        out="$root/qualification/slots-qualify.json"
    fi
fi
trap 'code=$?; printf "%s\n" "$code" > "logs/$tag.exit"' EXIT
if [[ ! -s "$out" ]]; then
    (
        echo 'Waiting for PRO 6000 diagnostic lease'
        exec 9>>"$PRO_GPU_LOCK"
        flock 9
        test -z "$(nvidia-smi -i "$PRO_GPU_UUID" --query-compute-apps=pid --format=csv,noheader)"
        echo 'PRO 6000 diagnostic lease acquired'
        python -u source/check_readout.py "$out" --modes "$@"
    )
fi
python -u source/run_readout.py --slot-qualification "$out" "${runner_flags[@]}"
