#!/usr/bin/env bash
# Called only after bridge.py has checked the base.sh digest.
set -euo pipefail
umask 077
source "$CT_ORIGIN/base.sh"
[[ "$PY" -ef "$AB4_PY" ]]
export PAPER9="${PAPER9:-${O:-}}" PAPER4="${PAPER4:-${W:-}}"
export SITE_MODEL9="$V/models/Qwen3.5-9B" SITE_MODEL4="$M"
"$PY" -B - <<'PY'
from pathlib import Path
from hashlib import sha256
from importlib.metadata import version
import os,sys,json
assert sys.flags.optimize==0 and version('sglang').startswith('0.5.19')
for n in '94':
    name=n+'B'; d=Path(os.environ['PAPER'+n])
    model=Path(os.environ['SITE_MODEL'+n])
    assert model.is_dir() and (model/'config.json').is_file(), name+' local model'
    assert (d/'src/paper.py').is_file() and (d/'selected.pt').is_file(), 'set PAPER'+n+' for the classifier'
    w=Path(os.environ['PREVIOUS'])/'deploy/P2'/name
    c=json.loads((w/'frozen.json').read_bytes())
    assert sha256((d/'selected.pt').read_bytes()).hexdigest()==c['paper']['sha256'], name+' classifier identity'
    assert "marginal(p,m,self.price)" in (w/'src/live.py').read_text()
    assert "q['p12_tau']" in (w/'src/reference.py').read_text()
print('PASS original Python, controllers, model roots and two classifier checkpoints')
PY
