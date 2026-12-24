#!/usr/bin/env bash
# Reconstruct the private run layout from the archived sources without launching a job.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
release="$repo/results/$(basename "$here")"
pilot="$repo/deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145"
dst=${1:?Provide an unused absolute path outside the checkout}
[[ "$dst" = /* && ! -e "$dst" && ! -L "$dst" ]]
parent=$(cd "$(dirname "$dst")" && pwd -P)
case "$parent/" in "$repo/"*) echo "Use a directory outside this checkout" >&2; exit 1 ;; esac
digest() {
  if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi
}
(cd "$release" && digest -c CHECKSUMS.sha256 >/dev/null)
(cd "$pilot" && digest -c CHECKSUMS.sha256 >/dev/null)
mkdir "$dst"
mkdir "$dst"/{cache,kit,site}
cp -R "$pilot" "$dst/pilot"
cp "$release"/src/{plan.py,site_run.py,run_all.sh,recheck.py,score.py,selftest.py} "$dst/kit/"
cp "$release"/src/{bridge.patch,report.py,recompute.py,report.sh,monitor.py} "$dst/site/"
cp "$here"/site/{env.sh,launch.sh,preflight.py} "$dst/site/"
cd "$dst"
chmod 700 kit/site_run.py kit/run_all.sh site/launch.sh site/report.sh
digest site/report.py site/recompute.py site/report.sh > site/report.ready
echo "Staged code only. Add the approved source cache and private environment before preflight."
