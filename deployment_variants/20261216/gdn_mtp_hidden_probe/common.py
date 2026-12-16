import os,json,csv,gzip,hashlib,sys,math,time
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
S=Path(__file__).resolve().parent
root=S.parent if (S.parent/'input').is_dir() else S.parents[2]
U=Path(os.getenv('HP_RUN',root/'run/gdn_mtp_hidden_probe_20261216'));I=Path(os.getenv('HP_INPUT',root/'input' if (root/'input').is_dir() else root/'run/gdn_mtp_hidden_probe_20261216/input'));R=I/'prior'
O=Path(os.getenv('HP_OUT',root/'results/gdn_mtp_hidden_probe_20261216'))
D=R/'data'
for p in [O,U,U/'fit',U/'logs',O/'figures']:p.mkdir(parents=True,exist_ok=True)
def read(f):return json.loads(Path(f).read_text())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def dump(f,x):
 Path(f).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,default=lambda v:v.tolist(),allow_nan=False))
def write(f,a):
 a=list(a);assert a
 with (gzip.open(f,'wt',newline='',compresslevel=4) if str(f).endswith('.gz') else open(f,'w',newline='')) as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in a for k in r)),lineterminator='\n')
  w.writeheader();w.writerows(a)
def lines(f):
 with (gzip.open(f,'rt') if str(f).endswith('.gz') else open(f)) as h:return list(csv.DictReader(h))
def load(f):
 with np.load(f,allow_pickle=False) as z:return dict(z)
def archive_gpu():
 # Bind the redacted public template to the private hardware receipt.
 with (I/'logs'/'qa.hw').open() as stream:
  _,device=csv.reader(stream,skipinitialspace=True)
 uuid=device[1].strip()
 if not uuid.startswith('GPU-') or len(uuid)!=40 or uuid!=os.getenv('HP_GPU_UUID',uuid):
  raise ValueError('Hardware receipt does not match the expected GPU')
 return uuid
def protocol_sha():
 template=(S/'protocol.json').read_bytes()
 if template.count(b'{GPU_UUID}')!=1:
  raise ValueError('Unexpected device field in public protocol')
 return hashlib.sha256(template.replace(b'{GPU_UUID}',archive_gpu()[4:].encode('ascii'))).hexdigest()
pr=read(S/'prior_protocol.json')
glist=('speed8','speed32')
A=load(D/'strict.npz');B=load(D/'initial.npz');old=load(D/'prior.npz')
n=A['n'];t=A['t'];L=A['L'];X=A['x'];ctx=A['ctx'];cv=A['fold'];G=A['group'];P=A['panel'];K=A['key']
V3=P=='V3';V4=~V3;size=len(L);ii=np.arange(size)
books={(g,f):read(D/f'{g}-{f}.json') for g in glist for f in range(4)}
fees={g:np.array(books[g,0]['fee']) for g in glist}
splits={g:np.array(books[g,0]['delta']) for g in glist}
def rate(y,z):return y.sum()/z.sum()
def pick(a,k):return a[np.arange(len(k)),k-1]
def masked(bits):return (bits & (1<<cv))>0
def one(f):return 1<<f
def valclock(r):
 if r==3:return t
 return np.where(V3[:,None],A['clocks'][:,:,r],t)
def fitclock(r):
 if r==3:return t
 return np.where(V3[:,None],A['clocks'][:,:,[j for j in range(3) if j!=r]].mean(2),t)
def oracle(y,z,ok):
 q=130.;i=np.arange(len(y))
 for _ in range(80):
  a=np.where(ok,y-q*z,-np.inf).argmax(1)
  r=rate(y[i,a],z[i,a])
  if abs(r-q)<1.e-10:return a
  q=r
 raise ValueError('nonconvergence')
def view(a,i):return {k:v[i] for k,v in a.items()}
def cat(xs):return {k:np.concatenate([x[k] for x in xs]) for k in xs[0]}
def path(act,s):
 m=np.ones(len(act),int);stop=m*0;first=stop.copy();calls=stop.copy();idx=np.arange(len(act));cost=np.full(len(act),s['fee'][1]);d=np.array(s['delta']);f=np.array(s['fee'])
 for j in range(1,15):
  row=idx[(m==j)&(stop==0)]
  a=act[row,j];assert (a!=0).all()
  calls[row]+=1;ok=a>0
  last=row[ok];stop[last]=a[ok];first[last]=j
  assert (a[ok]>=j).all()
  cost[last]+=d[j,a[ok]]
  go=row[~ok];m[go]-=a[~ok];cost[go]+=f[-a[~ok]]+d[j,m[go]]
 assert np.all((stop>=1)&(stop<=15))
 return stop,first,cost,calls
