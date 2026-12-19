from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib,csv,statistics,math,os,itertools,sys
import numpy as np
root=Path(os.getenv('RESULTS','.'))
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return list(csv.DictReader((root/p).open()))
def flatten(v):
 if isinstance(v,(list,tuple,dict)):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
 if isinstance(v,np.generic):return v.item()
 return v
def write(p,rows):
 records=list(rows)
 with (root/p).open('w') as f:
  columns=list(dict.fromkeys(k for r in records for k in r))
  w=csv.DictWriter(f,fieldnames=columns)
  w.writeheader()
  for r in records:w.writerow({k:flatten(v) for k,v in r.items()})
def jsonfile(name,x):
 (root/name).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False,default=flatten)+'\n')
def display(v):
 if v is None or v=='':return '—'
 if isinstance(v,(float,np.floating)):return f'{v:.3f}'
 return str(v)
def table(items,cols):
 return '| '+' | '.join(cols.values())+' |\n|'+'---|'*len(cols)+'\n'+'\n'.join('| '+' | '.join(display(x.get(k)) for k in cols)+' |' for x in items)+'\n'
def by(data,key):
 v=defaultdict(list)
 for a in data:v[key(a)].append(a)
 return v
def quantile(x):
 return tuple(np.percentile(x,[2.5,97.5]))
def paneldata():
 return {x['key']:dict(x,cell=x['group'].replace('speed','')+'K-'+x['entropy']) for x in load('inputs.csv')}
def delta(x,y):
 return next((i+1 for i,(a,b) in enumerate(zip(x,y)) if a!=b),min(len(x),len(y))+1 if len(x)!=len(y) else None)
