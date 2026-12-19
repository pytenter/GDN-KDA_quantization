"""Past-only host features and CPU analysis primitives."""
from pathlib import Path
import json,csv,hashlib,gzip
def read(f):return json.loads(Path(f).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(f):
 with open(f,newline='') as f:return list(csv.DictReader(f))
def put(f,v):Path(f).write_text(json.dumps(v,indent=1,allow_nan=False,ensure_ascii=False)+'\n')
def write(f,x):
 with open(f,'w',newline='') as stream:
  w=csv.DictWriter(stream,list(x[0]),lineterminator='\n');w.writeheader();w.writerows(x)
def stream(f):
 with gzip.open(f,'rt') as g:
  for s in g:yield json.loads(s)
def save(f,x):
 with gzip.GzipFile(str(f),'wb',mtime=0) as g:
  for a in x:g.write((json.dumps(a,allow_nan=False,separators=(',',':'))+'\n').encode())
def hist(past):
 # A depth-one acceptance right-censors the second position. Only
 # complete observations enter the corresponding denominator.
 r=past[-8:]
 u=[t['L'] for t in r];n=len(u)
 full=[t for t in r if t['k']>=2 or t['L']==0]
 def mean(k):return sum(u[-k:])/max(1,min(k,n))
 return [u[-1] if n else 0,mean(2),mean(4),mean(8),
   sum(v>=1 for v in u)/max(1,n),sum(t['L']>=2 for t in full)/max(1,len(full)),
   u[-1]-u[-2] if n>1 else 0,n,len(full),int(n==8 and len(full)==8 and min(u)>=2)]
hist_names='prev mean2 mean4 mean8 pass1 pass2 delta count observed2 streak8'.split()
def groups(m):
 p=['p1'] if m==1 else ['p2','p1','logsum2','pmin2','pmean2']
 h=p+hist_names
 x=lambda name:[name+str(i+1) for i in range(m)]
 return dict(F0=['p'+str(m)],F1=p,F2=h,F3=h+x('entropy')+x('pmargin')+x('gap'),
     H=h+x('entropy'),M=h+x('pmargin'),G=h+x('gap'))
