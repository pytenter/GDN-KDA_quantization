import json,hashlib,csv,os,sys,collections,array,time,math,statistics,shutil,itertools
from pathlib import Path
HOME=Path(__file__).resolve().parent
D=HOME if HOME.parent.name!='run' else HOME
W=HOME if (HOME/'config.json').exists() else HOME.parents[2]/'run'/HOME.name
R=HOME/'results' if W==HOME else HOME.parents[2]/'results'/HOME.name
R.mkdir(exist_ok=True)
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def digest(xs):return hashlib.sha256(array.array('I',xs).tobytes()).hexdigest()
def label(s):return hashlib.sha256(('446|'+str(s)).encode()).hexdigest()
def write(p,v):
 p.parent.mkdir(exist_ok=True,parents=True)
 t=p.with_suffix('.new');t.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda x:x.tolist())+'\n');t.replace(p)
def save(name,rows):
 rows=list(rows)
 if not rows:return
 p=R/(name+'.csv');t=p.with_suffix('.new')
 with t.open('w')as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
  w.writeheader();w.writerows(rows)
 t.replace(p)
def by(rows,*names):
 d=collections.defaultdict(list)
 for x in rows:d[tuple(x[n] for n in names)].append(x)
 return d
def div(x,y):return x/y if y else None
def first(a,b):return next((j for j,(x,y) in enumerate(zip(a,b),1) if x!=y),0 if len(a)==len(b) else min(len(a),len(b))+1)
A='lean';S='svip-tuned';C='v3';PLUS='svip-plus';MIN2='svip-min2';MIN3='svip-min3'
FX=['fixed'+str(i)for i in range(1,16)]
E=['svip-rule','svip-h2','svip-h4','svip-h6',S,'svip-h12','svip-h16','svip-h24','svip-h32']
FOLDS=read(W/'folds.json')
def name(band,mode,dev,rep=0):return f'{band}-{mode}-{dev}-{rep}'
def dest(*a):return W/'out'/name(*a)
def request(job,k,m,rep=0):return job/'requests'/f"early:{FOLDS[k]['group']}:{k}:{m}:{rep}.json"
def rounds(f):return f.parent.parent/'rounds'/f.name
def ks(g,d=None,rep=0):
 return sorted(k for k,v in FOLDS.items() if v['group']==g and (d is None or (v['device']+rep)%2==d))
def tasks(bands):
 ts={}
 for g in bands:
  for d in [0,1]:
   for phase in ['qualify','smoke','highref','cost','hi','div']:
    for rep in range(2 if phase=='hi' else 1):
     seq=ks(g,d,rep);assert len(seq)==16
     if phase in ('qualify','smoke'):seq=seq[:1]
     ts[name(g,phase,d,rep)]=dict(keys=seq,rep=rep,mode='test',band=g,device=d,phase=phase)
 return ts
