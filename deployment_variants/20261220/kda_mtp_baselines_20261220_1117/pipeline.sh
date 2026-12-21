#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
stage=$1
tag=owner-$(date -u +%Y%m%dT%H%M%S)-$$
exec >"ops/$tag.log" 2>&1
trap 'echo "$?" >"ops/$tag.rc"' EXIT
echo "$tag";date -u
"$PY" -uB selftest.py
"$PY" -uB orchestrate.py "$stage"
