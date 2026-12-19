"""Second implementation. Independent of training, SGLang, runner and report modules."""
from pathlib import Path
import hashlib,sys,json,gzip,csv,math,statistics,collections
import numpy as np
def load(p):return json.loads(p.read_bytes())
def csvrows(p):return list(csv.DictReader(open(p)))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def near(x,y):assert abs(float(x)-y)<0.000501,(x,y)
def check(d):
 train=load(d/'training.json');assert train['model_sha256']==sha(d/'models.json')
 model=load(d/'models.json')
 panel=csvrows(d/'panel.csv')
 assert len(panel)==384
 meta={q['key']:q for q in csvrows(d/'inputs.csv')}
 supplemental=csvrows(d/'extra_inputs.csv')
 assert len(meta)==32 and len(supplemental)==128
 for field in ('key','prompt_id','text_sha256','ling_sha256'):
  assert not {q[field] for q in supplemental}&{q[field] for q in meta.values()}
 assert not any(set(h['train']+h['external'])&set(h['test']) for h in model.values())
 traces={}
 with gzip.open(d/'rounds.jsonl.gz','rt') as f:
  for line in f:
   x=json.loads(line);assert x['seq'] not in traces;traces[x['seq']]=x['rounds']
 requests=csvrows(d/'requests.csv')
 assert len(requests)==len(traces)==384
 index={};signatures=collections.defaultdict(set);by=collections.defaultdict(list)
 considered=0
 for rec in requests:
  key,m,n,seq,rep=rec['key'],rec['method'],int(rec['n']),int(rec['seq']),rec['rep']
  assert int(rec['a1_equal'])==1 and all(rec[k]==v for k,v in panel[seq].items())
  assert key in model[rec['fold']]['test'] and rec['input_sha']==meta[key]['ling_sha256']
  assert panel[383-seq]['key']==key and panel[383-seq]['method']==m and panel[383-seq]['rep']!=rep
  assert n==int(rec['decode_n'])+1 and int(rec['first_n'])==1 and n<=4096
  assert int(rec['decode_ns'])+int(rec['ttft_ns'])==int(rec['total_ns'])
  assert (key,m,rep) not in index;index[key,m,rep]=rec
  signatures[key].add((rec['output_sha'],rec['n'],rec['end']))
  evidence=traces[seq];start=1;K=L=D=0;freq=[0]*5
  if m=='A':assert not evidence and int(rec['rounds'])==n-1
  else:
   for k,l,t,p,w,a in evidence:
    assert w==k+1 and p==start and 1<=t<=l+1<=w
    start+=t;assert start==n or t==l+1
    if m=='B':assert not a and k==2
    else:
     cap=4 if m in 'EF' else 15
     assert 1<=k<=cap and a and a[-1][2]==k
     for j,(obs,best,result) in enumerate(a,1):
      assert obs==j and j<=best<=cap
      want=-1 if best>j+1 else (1 if j==best==1 and m in 'DF' else j+1)
      assert result==want and ((result<0)==(j<len(a)))
     D+=len(a)
    K+=k;L+=l;freq[min(k-1,4)]+=1;considered+=1
   assert start==n and len(evidence)==int(rec['rounds'])
  by[rec['band'],m].append([n-1,int(rec['decode_ns']),n,int(rec['total_ns']),int(rec['rounds']),K,L,D,*freq])
 assert len(signatures)==32 and all(len(v)==1 for v in signatures.values())
 sums={k:np.array(v,dtype=np.float64).sum(0) for k,v in by.items()}
 assert len(sums)==12
 def tps(k,j):
  z=sums[k];return z[j]*1e9/z[j+1]
 for j,name in [(0,'T1_throughput'),(2,'T2_end_to_end')]:
  rows=csvrows(d/(name+'.csv'));assert len(rows)==12
  for r in rows:
   b=r['band'];k=b,r['method'];v=tps(k,j)
   near(r['tok_s'],v);near(r['Fixed2_pct'],100*(v/tps((b,'B'),j)-1));near(r['AR_pct'],100*(v/tps((b,'A'),j)-1))
 for r in csvrows(d/'T3_speculation.csv'):
  z=sums[r['band'],r['method']];near(r['N'],z[0]/z[4]);near(r['ms_round'],z[1]/z[4]/1e6)
  if z[5]:near(r['accept_pct'],100*z[6]/z[5])
 for r in csvrows(d/'T4_depth.csv'):
  z=sums[r['band'],r['method']]
  for i,q in enumerate(['k1_pct','k2_pct','k3_pct','k4_pct','k5plus_pct']):near(r[q],100*z[8+i]/z[4])
 for r in csvrows(d/'T5_controller.csv'):
  z=sums[r['band'],r['method']];near(r['checks_round'],z[7]/z[4]);near(r['checks_per_1k'],1000*z[7]/z[0])
  q=[]
  for x in csvrows(d/'diagnostic_pairs.csv'):
   if x['band']==r['band'] and x['method']==r['method'] and x['variant']=='live':q.append(float(x['us']))
  assert abs(float(r['live_us'])-statistics.mean(q))<=.00101
 for r in csvrows(d/'T6_pairs.csv'):
  b=r['band'];m,base=r['pair'].split('/');j=(0 if r['metric']=='decode' else 2)
  near(r['lift_pct'],100*(tps((b,m),j)/tps((b,base),j)-1))
  prompts=sorted((q['entropy'],q['key']) for q in panel if q['band']==b and q['rep']=='1' and q['method']==m)
  def total(x):
   return np.array([[sum(int(index[k,x,rep][field]) for rep in ('1','2')) for field in (['decode_n','decode_ns'] if j==0 else ['n','total_ns'])] for e,k in prompts],dtype=float)
  rng=np.random.default_rng(19031)
  counts=np.zeros((10000,16),dtype=np.int16)
  for offset in [0,8]:
   i=rng.integers(offset,offset+8,(10000,8))
   np.add.at(counts,(np.arange(10000)[:,None],i),1)
  def rates(x):
   a,b=(counts@total(x)).T
   return a/b
  ci=np.quantile(100*(rates(m)/rates(base)-1),[.025,.975])
  near(r['lo_pct'],ci[0]);near(r['hi_pct'],ci[1])
 return dict(passed=True,keys=len(signatures),requests=len(requests),spec_rounds=considered,methods=6,arms_equal_vs_A1=384,heldout_access=False,bootstrap=10000,tables=6)
if __name__=='__main__':
 d=Path(sys.argv[1]);out=check(d);print(out)
 (d/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
