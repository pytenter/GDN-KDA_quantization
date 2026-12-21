"""Independently check last exports, dev start identities, training traces and multiplicities."""
from pathlib import Path
import json,csv,math,sys,os,hashlib,statistics,collections
from safetensors import safe_open
import torch
import design,pilot,ling_head
from runner import read,rows,put
from ling_head import sha
root=Path('private/train')
g,_=pilot.catalog(Path(os.environ["FEATURES"]),ling_head.Config())
plan=design.read_plan(Path(os.environ["PLAN"]),g['train'])
original=read("results/historical.json")
def validate():
 dev={(r["doc"],r["first_unknown"]) for r in rows(root/'old_R4_s446/dev.csv')}
 assert len(dev)==256
 with safe_open(os.environ['BASE'],framework='pt') as f:
  keys=set(f.keys())
  bias=f.get_tensor('model.layers.24.mlp.gate.expert_bias')
 summary=[]
 paths=sorted(root.glob('R*_s*/done.json'))
 for p in paths:
  d=read(p);m=d["metrics"];t=d["training"]
  assert d['score_sha']==sha(p.parent/'dev.csv')
  assert t['updates']==256 and t['targets']==32504==sum(t['labels_by_depth'])
  assert t['trainable']==316604672 and abs(sum(t['mean_weight_by_depth'])-1)<1e-8
  wt=p.parent/'model-mtp.safetensors'
  assert m['sha']==sha(wt) and m['sha']!=original['R4']
  with safe_open(wt,framework='pt') as f:
   assert set(f.keys())==keys and len(keys)==403
   assert torch.equal(bias,f.get_tensor("model.layers.24.mlp.gate.expert_bias"))
  evalrows=rows(p.parent/'dev.csv')
  assert len(evalrows)==len(dev) and {(r['doc'],r["first_unknown"]) for r in evalrows}==dev
  assert m['L5']==statistics.mean(min(5,int(r['L15'])) for r in evalrows)
  order=design.sequence(plan,m['seed'])
  trace=[json.loads(x) for x in (p.parent/'trace.jsonl').read_text().splitlines()]
  assert len(trace)==len(order)==512
  for i,(r,(path,_,_,starts)) in enumerate(zip(trace,order)):
   step=i//2+1
   assert r['doc']==path.stem and r["step"]==step and r['labels']==4*len(starts)
   assert math.isfinite(r['loss']) and ((r['norm'] is None) if i%2==0 else math.isfinite(r['norm']))
   assert abs(r['lr']-m['lr']*(step/13 if step<=13 else .5*(1+math.cos(math.pi*(step-14)/243))))<1e-14
  summary.append(dict(**m,**t,dev_sha=d['score_sha'],trace_sha=sha(p.parent/'trace.jsonl')))
 if sys.argv[1]=='first':
  assert len(summary)==1 and summary[0]['tag']==design.REF.tag and summary[0]['seed']==446
 else:
  assert len(summary)==34 and len({m['tag'] for m in summary})==28
 put('results/training_'+sys.argv[1]+'.json',summary)
 print('Received and checked:',len(summary),flush=True)
if __name__=='__main__':validate()
