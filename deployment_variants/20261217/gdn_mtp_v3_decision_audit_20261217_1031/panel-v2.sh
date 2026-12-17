#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p panel
for f in tasks.json new-test.json input-tokens.json; do
 if [[ ! -L panel/$f ]]; then ln -s "../$f" "panel/$f"; fi
 test "$(readlink "panel/$f")" = "../$f"
done
test -s old.json
sha256sum --quiet -c controller-v2.sha256
