"""Independent audit of exported counts, token hashes, nesting, temporal masks and net ratios.
Uses only standard Python and NumPy. Never imports the GPU runner or table writers.
"""
from pathlib import Path
import csv,json,gzip,hashlib,sys,math,collections
import numpy as np
def load(p):return json.loads(p.read_bytes())
def records(p):
 with gzip.open(p,'rt') as fp:return [json.loads(line) for line in fp]
def csvread(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def close(x,y,tol=1e-7):assert abs(float(x)-float(y))<tol,(x,y)
def run(d,prev,checkall=True):
 meta={r['key']:r for r in csvread(d/'inputs.csv')}
 old={r['key']:r for r in csvread(prev/'requests.csv') if r['method']=='A' and r['rep']=='1'}
 assert len(meta)==len(old)==32
 q=csvread(d/'scan_requests.csv');assert len(q)==32
 obs=records(d/'trajectory.jsonl.gz')
 v={r['prefix_sha']:r for r in obs}
 assert len(v)==len(obs)
 prior=load(d/'models.json')
 assert hashlib.sha256((d/'models.json').read_bytes()).hexdigest()==load(prev/'training.json')['model_sha256']
 expected=set();summaries=[];bounds=load(d/'anchors.json')
 def checkreq(req):
  k=req['key']
  for f in ['input_sha','output_sha','end','n']:assert req[f]==old[k][f]
  assert req['input_sha']==meta[k]['ling_sha256']
  assert req['fold']==meta[k]['fold']
 for req in q:
  checkreq(req)
  k=req['key'];a=[o for o in obs if o['key']==k]
  assert len(a)==int(req['rounds'])
  p=1;last=[]
  for i,r in enumerate(a):
   assert r['fold']==int(req['fold']) and r['prompt_id']==meta[k]['prompt_id'] and r['k']==3
   assert r['round_id']==i and r['pos']==p and r['ctx']==int(req['length'])+p-1
   assert bool(r['terminal'])==(i==len(a)-1)
   assert 1<=r['N']<=r['L']+1<=4
   if i<len(a)-1:assert r['N']==r['L']+1
   assert r['count']==r['observed2']==len(last)
   assert r['prev']==(last[-1] if i else 0)
   assert r['delta']==(last[-1]-last[-2] if i>1 else 0)
   for j in (2,4,8):close(r[f'mean{j}'],sum(last[-j:])/max(1,min(i,j)))
   for j in (1,2):close(r[f'pass{j}'],sum(l>=j for l in last)/max(len(last),1))
   assert r['streak8']==int(len(last)==8 and all(x>=2 for x in last))
   for j in (1,2,3):
    close(r[f'p{j}']-r[f'second{j}'],r[f'pmargin{j}'],1e-5)
    close(r[f'p{j}']*math.exp(-r[f'gap{j}']),r[f'second{j}'],1e-5)
    pr=[r[f'p{u}'] for u in range(1,j+1)]
    close(sum(pr)/j,r[f'pmean{j}']);close(min(pr),r[f'pmin{j}'])
    close(math.log(math.prod(pr)),r[f'logsum{j}'],1e-5)
   p+=r['N'];last=(last+[r['L']])[-8:]
  assert p==int(req['n'])
  chosen=set(min(a,key=lambda x:abs(16*x['pos']-(2*j+1)*p))['prefix_sha'] for j in range(8))
  assert sorted(v[h]['pos'] for h in chosen)==bounds[k]['positions']
  expected|=chosen
 scan=records(d/'scan_branches.jsonl.gz')
 assert {r['prefix_sha'] for r in scan}==expected and len(scan)==len(expected)
 strict={};mm=[];profiles=0
 for r in scan:
  uid=r['prefix_sha'];s=v[uid];arm=collections.defaultdict(list)
  assert r['ok'] and r['turn']==s['round_id'] and r['pos']==s['pos']
  ch={(b['code'],b['k']):b for b in r['branches'] if b['kind']=='check'}
  assert len(ch)==6
  nested=True
  for k in (1,2,3):
   left,right=ch['Q',k],ch[str(k),k]
   for field in ('L','N','score_sha','chain','raw_hash','state','conv','target_kv','draft_kv','next_seed'):
    assert left[field]==right[field]
   nested&=left['chain']==ch['Q',3]['chain'][:k] and left['L']==min(k,s['L'])
   mm.append(left['ref']['rel_l2'])
  assert nested==r['nested']
  for b in r['branches']:
   if b['kind']=='profile':
    assert all(z['ms']>=0 for z in b['gpu'].values());profiles+=1
   if b['kind'] in ('native','wall'):
    k=b['preset'] or 0
    assert b['wall_ns']>0 and b['raw_hash']==ch['Q',k or 2]['raw_hash']
    arm[k].append((b['N'],b['wall_ns']))
  assert set(arm)==set(range(4)) and all(len(l)==3 for l in arm.values())
  if nested and r['remaining']>4:strict[uid]=arm
 assert max(mm)<1e-4 and profiles==4*len(scan)
 out=dict(prompts=len(q),rounds=len(obs),prefixes=len(expected),strict=len(strict),max_kda_rel_L2=max(mm),fixed_timings=9*len(expected),native_timings=3*len(expected),profiles=profiles)
 if not checkall:return out
 bank=load(d/'short.json');pred={r['prefix_sha']:r for r in records(d/'probabilities.jsonl.gz')}
 assert set(pred)==set(v)
 for f,x in bank.items():
  train={k for k,r in meta.items() if r['fold']!=f}
  assert train==set(x['train']) and (set(meta)-train)==set(x['test']) and len(train)==24
  for tag,m in x['models'].items():
   cols=m['features'];avail=m['m']
   assert not {'L','N','terminal','remaining','end','clip','k'}&set(cols)
   for name in cols:
    if name.startswith(('p','gap','entropy','log')) and name not in ('pass1','pass2','prev'):assert int(name[-1])<=avail
   subset=[s for s in obs if s['key'] in train and not s['terminal']]
   X=np.array([[z[c] for c in cols] for z in subset])
   assert len(subset)==m['n'] and np.allclose(X.mean(0),m['mean'])
   sd=X.std(0);sd[sd<1e-6]=1
   assert np.allclose(sd,m['scale'])
   test=[s for s in obs if s['key'] not in train]
   X=np.array([[z[c] for c in cols] for z in test])
   z=np.clip((X-m['mean'])/sd,-12,12)@m['coef']+m['bias']
   assert np.allclose(1/(1+np.exp(-np.clip(z,-50,50))),[pred[s['prefix_sha']][tag] for s in test],atol=1e-9)
  for b,c in x['cost'].items():
   ids=[u for u in strict if v[u]['key'] in train and v[u]['band']==b]
   assert len(ids)==c['n']
   t=np.array([[row[k] for k in (1,2,3)] for u,row in strict.items() if u in ids]).astype(float)
   sec=t[:,:,:,1]*1e-9
   rho=t[:,1,:,0].sum()/sec[:,1,:].sum()
   close(rho,c['rho']);close((sec[:,1,:]-sec[:,0,:]).mean()*rho,c['q2']);close((sec[:,2,:]-sec[:,1,:]).mean()*rho,c['q3'])
 for phase in ['branch','both']:
  if not (d/(phase+'_requests.csv')).exists():continue
  rr=csvread(d/(phase+'_requests.csv'))
  assert len(rr)==32
  for r in rr:checkreq(r)
  assert {x['prefix_sha'] for x in records(d/(phase+'_branches.jsonl.gz'))}==expected
 costs=csvread(d/'live_preset.csv');stats=csvread(d/'T7_pairs.csv')
 recorded={}
 for phase in ('branch','both'):
  file=d/(phase+'_branches.jsonl.gz')
  if not file.exists():continue
  for sample in records(file):
   uid=sample['prefix_sha']
   if uid not in strict:continue
   for z in sample['branches']:
    name=z['kind']
    if name not in ('preset','live'):continue
    key=(uid,z['policy'],z['rep'],name)
    assert key not in recorded
    recorded[key]=(z['k'],z['N'],z['wall_ns'])
 for rr in costs:
  for name in ('preset','live'):
   key=(rr['prefix_sha'],rr['policy'],int(rr['rep']),name)
   assert recorded.pop(key)==(int(rr['k']),int(rr['N']),int(rr[name+'_ns']))
 assert not recorded
 assert len(costs)>=len(strict)*3*14
 for r in stats:
  b,a=r['band'],r['policy'];same=[u for u in strict if v[u]['band']==b]
  is_oracle=a in ('O12','O23','O123')
  if is_oracle:
   # Independent fractional optimum certificate. If the reported ratio is
   # optimal, the sum of the locally best surpluses at its price is zero.
   price=float(r['rate0'])/1e9
   best={}
   def surplus(u,k):return sum(N-price*T for N,T in strict[u][k])
   for u in same:
    best[u]=max(map(int,a[1:]),key=lambda k:surplus(u,k))
   close(sum(surplus(u,best[u]) for u in same),0)
  n=t=fee=n2=t2=0
  sub=collections.defaultdict(list)
  for row in costs:
   if row['policy']==a and row['band']==b:sub[row['prefix_sha']].append(row)
  for u in same:
   k={'Native2':0,'P1':1,'P2':2,'P3':3}.get(a)
   if is_oracle:k=best[u]
   if k is None:
    assert len(sub[u])==3
    k=int(sub[u][0]['k'])
    fee+=sum(int(z['live_ns'])-int(z['preset_ns']) for z in sub[u])
   for N,T in strict[u][k]:n+=N;t+=T
   for N,T in strict[u][2]:n2+=N;t2+=T
  close(r['rate0'],n*1e9/t);close(r['rate_net'],n*1e9/(t+fee))
  close(r['net_pct'],100*(n*t2/(n2*(t+fee))-1))
  close(r['fee_us'],fee/(3000*len(same)))
  close(r['budget_us'],(n*t2/n2-t)/(3000*len(same)))
 out.update(passed=True,keys=len(q),comparisons=len(stats),paired_timings=len(costs))
 return out
if __name__=='__main__':
 result=run(Path(sys.argv[1]),Path(sys.argv[2]),'--first' not in sys.argv)
 print(result)
 if result.get('passed'):(Path(sys.argv[1])/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
