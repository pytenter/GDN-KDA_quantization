"""Read-only, independently recomputed audit of the released integer ledgers (numpy only)."""
from pathlib import Path
from collections import Counter,defaultdict
import gzip,sys,math,csv,json,statistics,hashlib
import numpy as np
def audit(p):
 def rows(n):
  with (p/n).open() as f:return list(csv.DictReader(f))
 conf=json.loads((p/'protocol.json').read_bytes())
 names=conf['design'];assert len(set(names))==9
 jobs={r['seq']:r for r in rows('jobs.csv')}
 req={r['seq']:r for r in rows('requests.csv')}
 assert len(req)==len(rows('requests.csv'))==1728
 assert set(req)=={i for i,x in jobs.items() if x['stage'].startswith('natural')}
 seen=defaultdict(set);bykey=defaultdict(list);bygroup=defaultdict(list)
 for i,x in req.items():
  assert all(jobs[i][k]==x[k] for k in ('card','key','method','rep'))
  assert int(x['n'])==int(x['decode_n'])+1 and int(x['total_ns'])==int(x['ttft_ns'])+int(x['decode_ns'])
  assert x['a1_match']=='1' and x['stop'] in ('stop','length')
  seen[x['key']].add((x['output_sha'],x['n'],x['input_sha'],x['stop'],x['fold'],x['entropy'],x['band']))
  bykey[x['card'],x['key'],x['method']].append(x)
  bygroup[x['card'],x['band'],x['method']].append(x)
 assert len(seen)==32 and all(len(v)==1 for v in seen.values())
 assert len(bykey)==576 and all(sorted(r['rep'] for r in v)==['1','2','3'] for v in bykey.values())
 assert len(bygroup)==36 and all(len(v)==48 for v in bygroup.values())
 totals=defaultdict(Counter);hashes=defaultdict(hashlib.sha256)
 def validate(arm,k,path):
  if arm=='C3':
   assert k==len(path)+1
   for j,vals in enumerate(path,1):
    assert vals[0]==j and vals[1]>=j and vals[2]==(j+1 if vals[1]<=j+1 else -1)==(j+1 if j==len(path) else -1)
   return
  if arm=='Q23':
   assert k in (2,3) and path==[[2,k,'LOCK',k]]
  elif arm in names[4:]:
   m=1
   for j,(i,u,op,v) in enumerate(path):
    assert i==m and m<=u<=15
    if op=='LOCK':assert j==len(path)-1 and v==u==k;m=-99
    else:
     assert op=='CHECK' and v in {'A':[],'B':[1],'C':[2],'D':[1,2],'D0':[1,2]}[arm]
     m+=v;assert m<15
   assert m==-99
  else:assert not path and (arm not in names[:2] or k==3)
 with gzip.open(p/'rounds.csv.gz','rt') as f:
  next(f)
  for line in f:
   id,s=line.rstrip('\n').split(',',1);hashes[id].update(s.encode())
   parts=s.split(',');j,b,k,l,n,t,r=map(int,parts[:7]);v=totals[id]
   assert j==v['rounds'] and b==v['decode_n']+1 and 0<=l<=k<=15 and n==l+1 and t==min(n,int(req[id]['n'])-b)
   path=[[int(a) if a.isnumeric() or a=='-1' else a for a in h.split(':')] for h in parts[7].split('|') if h]
   validate(req[id]['method'],k,path)
   assert r==len(path)
   v.update(['rounds','k'+str(k)]);v.update(dict(reads=r,decode_n=t,L=l,proposed=k,crop=n-t))
   if path:
    v['b2']+=sum(x[2:]==['CHECK',2] for x in path)
    v['b1']+=len(path)-1-sum(x[2:]==['CHECK',2] for x in path)
 for i,x in req.items():
  assert hashes[i].hexdigest()==x['path_sha']
  assert all(int(x[k])==totals[i][k] for k in ['rounds','decode_n','L','reads','b1','b2','proposed','crop',*[f'k{j}' for j in range(1,16)]])
 def close(a,b):assert abs(float(a)-b)<1.e-7,(a,b)
 def ratio(group,k,l):return sum(int(v[k]) for v in group)*1e9/sum(int(v[l]) for v in group)
 for x in rows('T6.csv'):
  g=bygroup[x['card'],x['band'],x['method']]
  close(x['decode_tok_s'],ratio(g,'decode_n','decode_ns'));close(x['e2e_tok_s'],ratio(g,'n','total_ns'))
 def ratios():
  strata=defaultdict(set)
  for r in req.values():strata[r['band'],r['entropy'],r['fold']].add(r['key'])
  rr=np.random.default_rng(446);bands=['8K','32K']
  assert len(strata)==16 and all(len(v)==2 for v in strata.values())
  rates={}
  for b in bands:
   seq=[key for i in sorted(strata) if i[0]==b for key in sorted(strata[i])]
   draw=rr.integers(2,size=(10000,8,2))
   w=np.zeros((10001,16),dtype=np.int64);w[0]=1
   for j in range(8):
    w[1:,2*j+1]=draw[:,j,:].sum(1)
    w[1:,2*j]=2-w[1:,2*j+1]
   for c in 'AB':
    for method in names:
     a=np.array([[sum(int(r[field]) for r in bykey[c,k,method]) for field in ['decode_n','decode_ns','n','total_ns']] for k in seq])
     v=w@a
     for t,z in enumerate(('decode','e2e')):rates[c,b,method,z]=v[:,2*t]/v[:,2*t+1]
  return rates
 rates=ratios();ci=rows('T7.csv');prim=[]
 for x in ci:
  c=x['card'];b=x['band'];z=x['metric'];m=x['method'];r=x['baseline']
  def rel(b):return rates[c,b,m,z]/rates[c,b,r,z]
  v=100*((np.sqrt(rel('8K')*rel('32K')) if b=='both' else rel(b))-1)
  close(x['gain_pct'],v[0])
  for field,k in [('lo95',.025),('hi95',.975),('lo99375',.003125),('hi99375',.996875)]:
   close(x[field],np.quantile(v[1:],k))
  if x['primary']=='1':
   assert b=='both' and c=='A' and z=='decode';prim.append([m,r])
 assert sorted(prim)==sorted(conf['primary']) and len(prim)==8
 for block,expect in [('price',11070),('snapshot',11808)]:
  ticks=rows(block+'_ns.csv');assert len(ticks)==expect
  units=defaultdict(dict);ref={};ixset=set()
  for x in rows(block+'_actions.csv'):
   ix=x['key'],x['anchor'],x['method'];assert ix not in ref
   ref[ix]=x
   assert int(x['n'])==int(x['L'])+1 and float(x['rel_l2'])<1e-4
   validate(x['method'],int(x['k']),json.loads(x['actions']))
   ixset.add(ix[:2])
  assert len(ref)==expect//3 and len(ixset)==246
  for x in ticks:
   ix=x['key'],x['anchor'],x['method']
   assert ref[ix]['k']==x['k'] and ref[ix]['n']==x['n'] and int(x['ns'])>0
   units[ix][x['rep']]=int(x['ns'])
  assert units.keys()==ref.keys() and all(set(v)==set('123') for v in units.values())
  if block=='snapshot':
   for row in rows('T4.csv'):
    m=row['method'];b=row['band']
    cells=[(ix,d) for ix,d in ref.items() if ix[2]==m and d['band']==b]
    for prefix,col in [('', 'online_tok_s'),('' if m in names[:2] else 'pre_','preset_tok_s')]:
     spent=sum(statistics.median(units[ix[0],ix[1],prefix+m].values()) for ix,d in cells)
     close(row[col],sum(int(d['n']) for ix,d in cells)*1.e9/spent)
  else:
   for row in rows('T4_oracle.csv'):
    lo,hi=map(int,row['range'].split('-'));r=float(row['tok_s'])
    lhs=sum(max(int(ref[k,a,str(j)]['n'])-r*statistics.median(units[k,a,str(j)].values())*1e-9 for j in range(lo,hi+1)) for k,a in ixset if ref[k,a,'3']['band']==row['band'])
    close(lhs,0.)
  charges=defaultdict(set)
  for r in rows(block+'_fee_ns.csv'):
   m,b,k,x,y=map(int,[r[q] for q in ('m','b','k','off','on')])
   assert (m==b==0 and k==3) or (1<=m and b in (1,2) and m+b==k<15)
   assert int(r['delta'])==y-x and min(x,y)>0
   charges[r['key'],m,b].add(r['rep'])
  assert len(charges)==806 and all(len(r)==3 for r in charges.values())
 return dict(requests=len(req),cells=len(bygroup),rounds=sum(v['rounds'] for v in totals.values()),intervals=len(ci),bootstrap=10000,primary=len(prim),fee_pairs_each=2418)
if __name__=='__main__':print(audit(Path(sys.argv[1])))
