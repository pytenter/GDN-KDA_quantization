#!/usr/bin/env bash
source env.sh
test -s private/model_paths.json
cmp ling.source.sha "${P27_PRIVATE:?Set the historical P2.7 private directory}/weights.sha"
cp ling.source.sha private/weights.sha
(cd "$P2_TARGET";sha256sum -c "$OLDPWD/ling.source.sha") >private/checks.log
test "$(grep -c ': OK$' private/checks.log)" = 42
echo 0 >private/weights.rc
sha256sum "$P2_DRAFT/model-mtp.safetensors" |grep '^43bda2b471817329b0d701e5e0c67996779b04cee377ac55205922b0cf960de6 ' >private/mtp.sha
"$PY" - <<'PY'
import json,subprocess,platform,os,hashlib
from pathlib import Path
from panel import read,put,h
a=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name','--format=csv,noheader'],text=True)
u=[l.split(', ')[0] for l in a.splitlines() if l.endswith(', NVIDIA GeForce RTX 4090')]
assert len(u)==len(set(u))==2
p=Path(os.environ['P2_TOOLCHAIN_ROOT'])/'src/sglang-v0.5.19/python'
missing=[]
refs=read('fixed/modules.json')
for k,v in refs.items():
 if k.startswith('sglang.'):
  f=p/k.replace('.','/')
  f=f/'__init__.py' if f.is_dir() else f.with_suffix('.py')
  if not f.is_file() or h(f.read_bytes())!=v:missing.append(k)
print('runtime diffs',missing[:20],len(missing),flush=True)
put('private/host.json',dict(host=platform.node(),gpu=u))
put('results/runtime_check.json',dict(uuid_sha=[h(s.encode()) for s in u],runtime_diffs=missing))
assert not missing,missing
PY
mkdir -p private/extra raw/train
