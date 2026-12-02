#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=$PWD
out=${DECODE_AB_OUT:-"$base/run/decode_ab_20261201"}
mkdir -p "$out"
python3 -B decode_ab/build.py "$out/build"
wrapper=gdn_sglang.sh
if [[ "$1" == kda ]]; then wrapper=kda_fused.sh; fi
# Inherit the installed CUDA/Triton environment. The trial uses the KDA 4090 for both models.
source <(sed -n '/^export /p; /^py=/p' "$wrapper")
export CUDA_VISIBLE_DEVICES=GPU-ea000002-0000-4000-8000-000000000002
export DECODE_AB_OUT="$out"
export PYTHONPATH="$base:$out/build:$base/gdn_cuda_graph:$base/run/kda_rental_20261201/kda_cuda_graph:$PYTHONPATH"
if [[ "$2" == preflight ]]; then
    exec "$py" -Bu "$base/decode_ab/preflight.py" "$1" "$out/${1}_preflight_v2.json"
fi
if [[ "$2" == long && "${DECODE_AB_EXTRA:-1}" == 1 ]]; then
    feature=grouped
    if [[ "$1" == kda ]]; then feature=sparse; fi
    stem="$out/$1/${feature}_layer_timing"
    if "$py" -Bu "$base/decode_ab/preflight.py" "$1" "$stem.partial.json" --timing "--$feature-only"; then
        mv "$stem.partial.json" "$stem.json"
        set -- "$@" --qualify-extra
    else
        echo "Additional kernel failed its separate fixture ($?)." >&2
    fi
fi
if [[ "$2" == speed && ! -f "$out/$1/layer_timing.json" ]]; then
    if "$py" -Bu "$base/decode_ab/preflight.py" "$1" "$out/$1/layer_timing.partial.json" --timing; then
        mv "$out/$1/layer_timing.partial.json" "$out/$1/layer_timing.json"
    else
        echo "Layer timing failed ($?). Full-model timing proceeds independently." >&2
    fi
fi
exec "$py" -Bu "$base/decode_ab/benchmark.py" "$@"
