from pathlib import Path
import json,csv,os,sys,collections,statistics,math
import numpy as np
from common import *
def diagnostics(g):
 data=[]
 for j in sorted((W/'out').glob(g+'-div-*-0')):
  for fp in sorted((j/'cross').glob('*.json')):
   u=read(fp);t=u['rows'][0];offset=u['divergence']['div']-u['generated']-1
   data.append((u,fp,t,offset))
 if not data:return
 import torch
 def get(f):return torch.load(f,map_location='cpu',weights_only=True)
 def norm(x,y):
  if isinstance(x,list):
   assert len(x)==len(y)
   return math.sqrt(sum(float((a.float()-b.float()).square().sum())for a,b in zip(x,y))/max(1e-20,sum(float(a.float().square().sum()) for a in x)))
  return float((x.float()-y.float()).norm()/x.float().norm().clamp_min(1e-20))
 out=[];wd=[]
 for u,fp,t,i in data:
  a=get(fp.with_suffix('.native.pt'))
  for v in u['rows'][2:]:
   b=get(fp.with_suffix('.w'+str(v['k'])+'.pt'));n=min(t['k'],v['k'])+1
   wd.append(dict(key=u['key'],source=u['source'],k=t['k'],width=v['k']+1,offset=i,covers=int(i<n),max_abs=float((a['logits'][:n].float()-b['logits'][:n].float()).abs().max()),at_div=float((a['logits'][i].float()-b['logits'][i].float()).abs().max())if i<n else None,change=int(t['top'][i]!=v['top'][i])if i<n else None))
 for k in sorted({u['key']for u,*_ in data}):
  p={u['source']:(u,fp,t,i)for u,fp,t,i in data if u['key']==k}
  u,f,m,i=p[A];v,h,n,b=p[S];same=u['prefix']==v['prefix'] and u['generated']==v['generated']
  x=get(f.with_suffix('.native.pt'));y=get(h.with_suffix('.native.pt'))
  item=dict(key=k,group=g,same_start=same,A_gen=u['generated'],S_gen=v['generated'],div=u['divergence']['div'],A_k=m['k'],S_k=n['k'],A_margin=m['margin'][i],S_margin=n['margin'][b],delta_logit=float((x['logits'][i]-y['logits'][b]).float().abs().max()),same_consumed=same and m['cand'][:i+1]==n['cand'][:b+1],same_history_kv=same and u['prefix_kv']==v['prefix_kv'],same_state=same and u['state']==v['state'],cause='unresolved')
  def before(z):
   req=request(dest(g,'div',FOLDS[k]['device']),k,z['source'])
   seq=[q for q in read(rounds(req))if q['before']<z['generated']]
   return [(q['before'],q['after'],q['verify_width']) for q in seq]
  hx,hy=before(u),before(v)
  item.update(same_complete_chain=m['cand']==n['cand'],prior_A_rounds=len(hx),prior_S_rounds=len(hy),same_prior_segments=([q[1] for q in hx]==[q[1] for q in hy]) if same else None,same_prior_widths=hx==hy if same else None,A_ring='|'.join(map(str,u['ring0'])),S_ring='|'.join(map(str,v['ring0'])))
  def logical(q,z):
   count,base,_=z['ring0']
   slot=(torch.arange(count)+base)%32
   return q['active'][:2]+[w.index_select(2,slot) for w in q['active'][2:]]
  def digest_state(ts):
   h=hashlib.sha256()
   for t in ts:h.update(t.contiguous().view(torch.uint8).numpy())
   return h.hexdigest()
  ld,rd=logical(x,u),logical(y,v)
  assert digest_state(ld)==u['state'] and digest_state(rd)==v['state']
  if same and u['ring0'][0]==v['ring0'][0]:
   item['logical_state_relL2']=norm(ld,rd)
   item['convolution_relL2']=norm(ld[0],rd[0])
   if u['ring0'][0]:item['active_ring_relL2']=norm(ld[2:],rd[2:])
  if same:
   item.update(last128_target=norm(x['recent'][:16],y['recent'][:16]),last128_draft=norm(x['recent'][16:],y['recent'][16:]),seed=norm(x['seed'],y['seed']))
   if u['ring0'][:2]==v['ring0'][:2]:item['checkpoint']=norm(x['temporal'],y['temporal'])
  for src,z,a,r in [(A,u,m,i),(S,v,n,b)]:
   peer=n if src==A else m
   swapped=next((t for t in z['rows'][2:] if t['k']==peer['k']),None)
   item[src+'_same_state_width_flip']=int(swapped['top'][r]==peer['top'][i if src==S else b] and swapped['top'][r]!=a['top'][r]) if swapped and r<=peer['k'] else None
  out.append(item)
 save(g+'_state_diagnostics',out);save(g+'_logits',wd)
def ledger():
 if not (W/'journal.jsonl').exists():return
 events=[json.loads(s)for s in (W/'journal.jsonl').read_text().splitlines()]
 data=[];launched={};seen=set()
 for r in events:
  if r['event']=='launch':launched[r['name']]=r['utc']
  if r['event']!='verified':continue
  name=r['name'];job=W/'out'/name
  if not (job/'SEALED').is_file() or name in seen:continue
  seen.add(name)
  stats=[read(f) for f in (job/'requests').glob('*.json')]
  end=next((y['utc'] for y in reversed(events) if y['event']=='exit' and y['name']==name and y['utc']<=r['utc']),None)
  data.append(dict(job=name,band=r['band'],phase=r['phase'],device=r['device'],requests=len(stats),starts=r['starts'],peak_mib=r['peak'],request_s=sum(v['seconds']for v in stats),new_tokens=sum(v['output_tokens']for v in stats),disk_B=sum(f.stat().st_size for f in job.rglob('*') if f.is_file()),wall_s=end-launched[name] if end and name in launched else None))
 save('resource',data)
if __name__=='__main__':
 for g in ['speed32','speed8']:diagnostics(g)
 ledger()
