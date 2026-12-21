import torch,os,json,hashlib
from pathlib import Path
from collections import Counter
from runner import read,put,dest,h,ids
from capture import save_record,meta
from ling_head import sha
def diff(a,b):
 d=(a.float()-b.float())
 return dict(neq=int((a!=b).sum()),max_abs=d.abs().max().item(),rel=float(d.norm()/a.float().norm().clamp_min(1e-12)))
def go(run,inputs,mode):
 queue=read('private/queue.json')
 short=[r for r in queue if r['split']=='train' and 45<len(r['input_ids'])<100][:3]
 if mode=='service':
  for i,r in enumerate(short):
   key='short'+str(i);inputs[key]=r['input_ids']
   rec=run(key,3,'pref',24)
   assert rec['ids']==read('private/probe/'+key+'.json')['ids']
  return
 def ar(key,tt,limit):
  inputs[key]=tt;o=run(key,0,'data',limit)
  p=dest/(o['rid']+'.features')
  tid,pos,y,top=torch.load(p,map_location='cpu',weights_only=True)
  seq=torch.tensor(tt+o['ids'])
  assert torch.equal(tid,seq[:-1]) and torch.equal(pos,torch.arange(len(y))) and tuple(y.shape)==(len(seq)-1,1536)
  assert torch.equal(top,seq[len(tt):]) and torch.isfinite(y).all()
  p.unlink()
  return o,seq,y
 Path('private/probe').mkdir(exist_ok=True)
 checks=[]
 for i,r in enumerate(short):
  k='short'+str(i);tt=r['input_ids']
  o,seq,y=ar(k,tt,24)
  put('private/probe/'+k+'.json',o)
  torch.save(dict(h=y,ids=seq,prompt_len=len(tt)),Path('private/probe')/(k+'.pt'))
  x=seq[:-1].tolist();p=len(tt);cut=p-3
  a,_,z=ar(k+'all',x,2)
  xx=x.copy();xx[cut:]=[(u+421)%150000 for u in x[cut:]]
  _,_,mut=ar(k+'mut',xx,2)
  _,_,trunc=ar(k+'cut',xx[:cut],2)
  _,seq2,y2=ar(k+'repeat',tt,24)
  assert torch.equal(seq,seq2) and torch.equal(y,y2)
  causal=diff(z[:cut],mut[:cut])
  assert causal['neq']==0,causal
  checks.append(dict(key=k,p=p,n=o['n'],prompt_hash=ids(tt),replay_last_id_match=a['ids'][0]==o['ids'][-1],
      replay=diff(y,z[:len(y)]),truncated=diff(z[:cut],trunc[:cut]),changed_future=causal,repeat_exact=True,greedy_matches=o['n']))
  print('CAUSAL',checks[-1])
 put('results/causal.json',checks)
 if os.getenv("PROBE_ONLY"):return
 out=Path('private/features');out.mkdir(exist_ok=True)
 signature=h(json.dumps(dict(weights=sha('fixed/weights.csv'),cap=256,route='A1-greedy-postnorm-v1',argv=read(dest/'manifest.json')['argv'],collector=sha('src/feature_taps.py'),tokenizer=read('fixed/assets.json')['tokenizer']),sort_keys=True).encode())
 totals=Counter();counts=Counter();lengths=[];generated=0
 ledger=Path('private/features_ledger');ledger.mkdir(exist_ok=True)
 for d in queue:
  g=d['split'];key=d['id'];p=len(d['input_ids'])
  if totals[g]>={'train':512,'dev':64}[g]:continue
  rec=ledger/(key+'.json');f=out/(key+'.safetensors')
  if not rec.exists():
   o,seq,y=ar(key,d['input_ids'],256)
   if o['n']>=(5 if g=='train' else 16):
    if not f.exists():save_record(f,seq,y,p,g,signature)
    else:
     from safetensors.torch import load_file
     prior=load_file(str(f));assert torch.equal(prior['ids'],seq) and torch.equal(prior['h'],y)
   put(rec,dict(id=key,signature=signature,split=g,topic=d['topic'],n=o['n'],input_len=p,input_sha=o['input_sha'],output_sha=o['output_sha'],end=o['finish']['type'],file=sha(f) if f.exists() else None))
  entry=read(rec);assert entry['signature']==signature and entry['input_sha']==ids(d['input_ids'])
  if not entry['file']:continue
  assert sha(f)==entry['file']
  m,n,dim=meta(f);assert m['signature']==signature and m['split']==g and m['id']==key and int(m['prompt_len'])==p and n==p+entry['n'] and dim==1536
  totals[g]+=1;counts[g+'/'+d['topic']]+=1;lengths.append(p);generated+=entry['n']
  print('CAPTURED',dict(totals),generated,flush=True)
 assert totals=={'train':512,'dev':64} and len(list(out.glob('*.safetensors')))==576,totals
 put('results/features.json',dict(eligible=totals,signature=signature,topics=counts,prompt_tokens=[min(lengths),max(lengths)],generated=generated,short_excluded=len(list(ledger.glob('*.json')))-576))
