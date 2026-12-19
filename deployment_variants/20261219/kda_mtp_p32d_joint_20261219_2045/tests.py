"""CPU liveness and guard tests. Never uses model inputs or launches GPU work."""
import os,sys,ast,types,importlib
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as NS
sys.path.insert(0,'src')
from joint_check import check,route,METHODS,evaluate
from shared import rows,read
from natural import tasks
def test(d):
 for f in Path('src').glob('*.py'):ast.parse(f.read_text())
 tbl=rows(d/'inputs.csv')
 for b in ['32K','8K']:
  os.environ['BAND']=b
  x=list(tasks(tbl,list(METHODS),True));assert len(set(x))==len(x)==128
  assert all(b[:-1] in k for k,m,r in x)
  assert [v[:2] for v in x[:64]]==[v[:2] for v in reversed(x[64:])]
  assert all(set(Counter(m for k,m,r in x[i:64:4]).values())=={4} for i in range(4))
 top={r['key']:r for r in tbl};bank=read(d/'short.json')
 for key in top:
  for i in (1,2):
   p,t=evaluate(bank,key,top,i,[0.7]*i);assert 0<p<1 and 0<t<1
 sys.modules['torch']=types.ModuleType('torch')
 import decision,ahead
 for m in METHODS[1:]:
  for early,late in [(0,0),(0,1),(1,0),(1,1)]:
   hits=[];log=[]
   def graph(j):
    def run():hits.append(j)
    return NS(replay=run)
   o=NS(seg=NS(stage=lambda i,j:log.append((i,j))),adaptive=m,forced=None,cur={'actions':[]},arm_id=route(m)[2],
    sgraph={'F0_1':graph(1),'F1_2':graph(2)},answer=NS(item=lambda:early),pending=False,
    cpu_word=NS(copy_=lambda *a,**kw:None,item=lambda:late),fence=NS(record=lambda:None,synchronize=lambda:None))
   k=decision.choose(o)
   if o.pending:
    try:ahead.resolve(o)
    except ahead.Expand:k=3
   assert k==(1 if m!='OF1' and not early else (2 if m=='DF0' else 2+late))
   assert hits==([1] if m=='DF0' or k==1 else [2] if m=='OF1' else [1,2])
   assert not o.pending and log==([] if k==1 else [(1,2)])
   assert len(o.cur['actions'])==len(hits)
 print('PASS schedules, folds, 12 mock branches, no extra second step')
if __name__=='__main__':test(Path(sys.argv[1]))
