#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
prior=$(cd "${1:?completed prior FP32/LeapQuant run directory}" && pwd -P)
run=$(mkdir "${2:?new run directory}" && cd "$2" && pwd -P)

test "$(cat "$prior/capture/exit.code")" = 0
test -s "$prior/capture/layer0.pt"
test -s "$prior/q30_trace.json"
(
  cd "$prior"
  sha256sum -c <<'HASHES'
e4929f8ece9eaafb39ba3e4953af3b235015aeaf028a1c382438847720af4fed  source/leap_codec.py
8785d7f9b97e65bc8b876dba820da526d046167a51a1fd721acf3854d5e06295  source/window_kernel.py
7152b197f95a5ef2d0b059594ae4d75bba14aaeb709eec3be28975dd83878a26  q30_trace.json
efa041f82c86bec0f3c9bc0e241d58a11252b0e043dde7a7ec3d59d176a2e9a3  capture/layer0.pt
c8ba1dea51f2e6f4b1adda7f639731d2873af7b789af6ae9029835a60879a058  source/engine_profile.py
HASHES
)
cp -a "$prior/source" "$run/"
ln -s "$prior/capture" "$run/capture"
ln -s "$prior/q30_trace.json" "$run/q30_trace.json"
cp "$here/leap_readout.py" "$here/layer_profile.py" "$here/compare_logits.py" "$run/source/"
patch --batch -d "$run/source" -p0 < "$here/engine_profile.patch"
cp "$here/launch.sh" "$here/summarize.py" "$run/"
(
  cd "$run"
  sha256sum source/*.py source/kda_flags.json q30_trace.json capture/layer0.pt > SOURCE_SHA256SUMS
)
printf '%s\n' "$run"
