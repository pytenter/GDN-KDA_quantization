#!/usr/bin/env bash
# Called only after bridge.py has checked the base.sh digest.
set -euo pipefail
umask 077
source "$CT_ORIGIN/base.sh"
[[ "$PY" -ef "$AB4_PY" ]]
export SITE_MODEL9="$V/models/Qwen3.5-9B" SITE_MODEL4="$M"
"$PY" -B - <<'PY'
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import os,sys,json
assert sys.flags.optimize==0 and version('sglang').startswith('0.5.19')
for n in '94':
    name=n+'B'
    model=Path(os.environ['SITE_MODEL'+n])
    assert model.is_dir() and (model/'config.json').is_file(), name+' local model'
    w=Path(os.environ['PREVIOUS'])/'deploy/P2'/name
    c=json.loads((w/'frozen.json').read_bytes())
    assert "marginal(p,m,self.price)" in (w/'src/live.py').read_text()
    assert "q['p12_tau']" in (w/'src/reference.py').read_text()
print('PASS original Python, controllers, model roots')
PY
for i in 9 4;do
 if [[ "$i" == 9 ]];then
   a="${PAPER9:-${O:-}}"; h=9aeb57881e5f22fdccf95a4d1f4369085db2e22bc31e020bf6f5da2093577b3d
 else
   a="${PAPER4:-${X4:-}}"; h=3bae479e142da43e39dda90d288bb8e13984a4e6ba3bcb1c411a8dc9b25f2674
 fi
 [[ -r "$a/src/paper.py" && -r "$a/selected.pt" ]] || { echo "Set PAPER$i to the SpecDec++ deployment"; exit 1; }
 [[ "$(sha256sum "$a/selected.pt" | cut -d' ' -f1)" == "$h" ]]
done
