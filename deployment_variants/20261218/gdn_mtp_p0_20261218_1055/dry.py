"""No model/gpu initialisation, statically check the proposed panel."""
import json,hashlib,sys,collections
from pathlib import Path
import order
def rd(x):return json.loads(x.read_bytes())
cells={};folds={}
for d,root in enumerate(map(Path,sys.argv[1:])):
 tasks=rd(root/'tasks.json');folds=rd(root/'folds.json');plan=rd(root/'old.json')
 assert set(order.sequence(d))==set(tasks) and len(tasks)==16
 assert all(v['cap']==4096 for v in plan.values())
 for n,t in tasks.items():
  assert len(t['keys'])==8 and t['device']==d
  for k,m in t['jobs']:
   cell=(k,m,t['rep']);assert cell not in cells;cells[cell]=d
 for rep in [0,1]:
  a=[k for (k,m,r),gpu in cells.items() if r==rep and m=='ar' and d==gpu]
  assert len(a)==32 and set(collections.Counter((folds[k]['fold'],folds[k]['group'])for k in a).values())=={4}
 for file in ('actions.py','live.py','predict3.py','dispatch3.py','paired_deep.py','draft_grouped.py','online3.py','numeric.py','align_attention.py','strict.py','coherent.py','attention.py'):
  assert (root/'src'/file).read_bytes()==(Path(sys.argv[1])/'src'/file).read_bytes()
assert len(cells)==512
for key in folds:
 for m in ['fixed3','linear11','lean11']:
  assert [cells[key,m,r] for r in [0,1]]==[cells[key,'ar',r] for r in [0,1]]
 assert cells[key,'ar',0]!=cells[key,'ar',1]
print('CPU plan OK',len(cells),'cells',len(folds),'prompts')
