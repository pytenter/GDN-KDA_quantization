"""Reproducible, outcome-blind panel and historical full-length sanity check."""
import csv,hashlib,itertools,statistics,math,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BANDS=('8K','32K')
CARDS=('A','B')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def readrows(p):
 with open(p,encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def write(p,a):
 with open(p,'w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,sort_keys=True)+'\n')
def variants():
 a={}
 def add(name,kind,m=0,alpha=1.,weight=1.,epsilon=0.):
  a[name]=dict(kind=kind,m=m,alpha=alpha,weight=weight,epsilon=epsilon)
 for name in ('Native3','Segmented3','D','D0'):add(name,'parent')
 for kind in ('S','Strict'):
  for m in (1,2,3):
   for v in (100,90,80,70,60):add(f'{kind}{m}a{v}',kind,m,v/100)
 for m in (2,3):
  for w in (12,15,20):add(f'S{m}w{w}','S',m,weight=w/10)
  add(f'Probe{m}','probe',m)
 for e in (0,5):add(f'Feed{e}','online',epsilon=e/100)
 assert len(a)==44
 return a
def panel(rows):
 meta={}
 for r in rows:
  if r['method']=='Native3':
   v=(r['band'],int(r['fold']),r['entropy'],r['input_sha'])
   assert meta.setdefault(r['key'],v)==v
 assert len(meta)==32
 out=[]
 for stage in ('screen','confirm'):
  for band in BANDS:
   for f in range(4):
    e='high' if (f+int(stage=='confirm'))%2==0 else 'low'
    keys=[k for k,v in meta.items() if v[:3]==(band,f,e)]
    assert len(keys)==2
    k=min(keys,key=lambda k:digest('446:'+k))
    card=CARDS[(f//2+int(stage=='confirm'))%2]
    out.append(dict(phase=stage,card=card,band=band,key=k,fold=f,entropy=e,input_sha=meta[k][3]))
 assert len({p['key'] for p in out})==16
 return out
def jobs(pts,phase,names):
 assert len(set(names))==len(names) and 'Native3' in names and all(n in variants() for n in names)
 a=[]
 for card in CARDS:
  pp=sorted((p for p in pts if p['phase']==phase and p['card']==card),key=lambda p:(int(p['fold'])%2,p['band']=='8K'))
  assert len(pp)==4
  # Different randomized method order on each question. Reverse on the second pass.
  for rep in range(1,2 if phase=='screen' else 3):
   for p in pp if rep==1 else reversed(pp):
    for n in sorted(names,key=lambda n:digest('446:'+p['key']+':'+n),reverse=(rep==2)):
     a.append(dict(seq=len(a)+1,stage='natural'+card,card=card,band=p['band'],key=p['key'],method=n,rep=rep,cap=512 if phase=='screen' else 1024))
 return a
def gmean(x):return math.exp(statistics.mean(map(math.log,x)))
def pilot(rows,pts):
 t={(r['card'],r['key'],int(r['rep']),r['method']):r for r in rows}
 assert len(t)==len(rows) and all(int(r['a1_match'])==1 for r in rows)
 rr=[r for r in rows if r['card']=='A' and r['rep']=='1' and r['method']=='Native3']
 def speed(c,keys,reps,m):
  x=[t[c,k,r,m] for k in keys for r in reps]
  return sum(int(i['decode_n']) for i in x)*1e9/sum(int(i['decode_ns']) for i in x)
 def gain(c,keys,reps):return speed(c,keys,reps,'C3')/speed(c,keys,reps,'Native3')
 res={'note':'Full natural historical outputs only. Overlapping panels, no inference on a 512-token cutoff or on new methods.'}
 for band in BANDS:
  rb=[r for r in rr if r['band']==band]
  panels=[list(keys) for high in itertools.combinations(range(4),2)
           for keys in itertools.product(*[[i['key'] for i in rb if int(i['fold'])==f and (i['entropy']=='high')==(f in high)] for f in range(4)])]
  assert len(panels)==96
  for ca in ('A','B','split'):
   def ratio(keys,reps):
    if ca!='split':return gain(ca,keys,reps)
    return gmean([gain('A',keys[:2],reps),gain('B',keys[2:],reps)])
   gains=[100*(ratio(keys,[r])-1) for keys in panels for r in (1,2,3)]
   q=statistics.quantiles(gains,n=100,method='inclusive')
   selected=[p['key'] for p in pts if p['phase']=='screen' and p['band']==band]
   full=[gain(c,[i['key'] for i in rb],(1,2,3)) for c in (CARDS if ca=='split' else [ca])]
   res[band+'_'+ca]=dict(full_pct=100*(gmean(full)-1),runs=len(gains),above0=sum(i>0 for i in gains),p05=q[4],p95=q[94],selected_pct=[100*(ratio(selected,[r])-1) for r in (1,2,3)])
 for phase,cap,n in [('screen',512,len(variants())),('confirm',1024,3*2)]:
  for c in CARDS:
   mins=0
   for p in pts:
    if (p['phase'],p['card'])!=(phase,c):continue
    x=[t[c,p['key'],r,'Native3'] for r in (1,2,3)]
    mins+=statistics.median((int(i['ttft_ns'])+int(i['decode_ns'])*min(1,(cap-int(i['first_n']))/int(i['decode_n'])))/6e10 for i in x)*n
   res[phase+'_'+c+'_estimated_service_min']=mins
 return res
if __name__=='__main__':
 path=Path(sys.argv[1])/'requests.csv'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='a6db96ca5b11e77f68ea432dc9b7d3da6b1d67db87895ee82571f59102479f58'
 rows=readrows(path);pp=panel(rows);vs=variants();hist=pilot(rows,pp)
 write(ROOT/'panel.csv',pp);write(ROOT/'jobs.csv',jobs(pp,'screen',list(vs)))
 dump(ROOT/'variants.json',vs);dump(ROOT/'historical.json',hist);print(json.dumps(hist,indent=2))
