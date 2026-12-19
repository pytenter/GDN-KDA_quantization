#!/usr/bin/env bash
set -euo pipefail
umask 077
source private/env
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1
test "$(cat ops/after-$1.rc)" = '0'
"$PY" validate_private.py "$2"
"$PY" crosscheck.py
(
cd results
find . -type f ! -name '._*' ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum -c SHA256SUMS >../ops/archive-check
)
tar -czf "ops/results-$1.tgz" --exclude='._*' results
sha256sum "ops/results-$1.tgz" >"ops/results-$1.sha"
echo OK
