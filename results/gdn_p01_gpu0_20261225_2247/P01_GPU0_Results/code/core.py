import os,sys,json,hashlib,csv,math,itertools,io,struct,collections,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
MODELS=['9B','4B']
BANDS=['8K','32K']
FIX={'9B':{'8K':5,'32K':4},'4B':{'8K':5,'32K':5}}
FULL='linearTau11'; STATIC='linearStatic11';SHUF='shuffled';FORCE='force15'; SEEDS=[446,447,448]
PANEL='fed000ab7256805534cccf4b7707eeee8b69044f3bdf602a00685f9e3c066fc1'
def blob(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def ih(ids):return digest(struct.pack('<%dI'%len(ids),*ids))
def sha(p):return digest(Path(p).read_bytes())
def rd(p):return json.loads(Path(p).read_bytes())
def write(p,v):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(p.suffix+'.part')
 b=v if type(v)==bytes else (v.encode() if type(v)==str else blob(v)+b'\n')
 tmp.write_bytes(b);os.replace(tmp,p)
def same(p,v):
 if p.exists():assert (p.read_bytes()==v if type(v)==bytes else rd(p)==v),p.name
 else:write(p,v)
def csvb(rows):
 out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
 w.writeheader();w.writerows(rows);return out.getvalue().encode()
def readcsv(p):
 with Path(p).open() as f:return list(csv.DictReader(f))
def panel():
 assert sha(R/'panel.csv')==PANEL
 z=readcsv(R/'panel.csv');assert len(z)==len(set(x['unit'] for x in z))==32
 assert collections.Counter((x['dataset'],x['stratum'],x['fold']) for x in z)=={k:2 for k in itertools.product(BANDS,['high','low'],'0123')}
 return z
def sources(items,x):
 donors=sorted(q['unit'] for q in items if q['dataset']==x['dataset'] and q['stratum']==x['stratum'] and q['fold']!=x['fold'])
 assert len(set(donors))==len(donors)==6 and x['unit'] not in donors
 return donors
def shuffled(pool,sd,model,band,unit):
 assert pool and 2<=min(pool)<=max(pool)<=15 and int(sd) in SEEDS
 plan=[];i=0
 while len(plan)<4096:
  seed=int(digest(f'{sd}|{model}|{band}|{unit}|{i}'.encode()),16)
  plan+=np.random.Generator(np.random.PCG64(seed)).permutation(pool).tolist();i+=1
 return plan[:4096]
def override(word,m,k):
 assert 1<=m<k<=15 and word in (-1,m+1,m+16)
 assert m!=14 or word!=-1
 return -1 if m<k-1 else k
def check_moves(raw,moves,depth,forced,extended):
 assert len(moves)==len(raw)==depth-1 and 2<=depth<=15
 for m,(w,x) in enumerate(zip(raw,moves),1):
  y=override(w,m,depth)
  assert x==y
  if not forced:assert x==(m+1 if w>15 else w)
 assert extended==(raw[-1]>15)
def eligible(n,before):return n-before>16
def perm(k,L,nperm=1000,seed=446):
 a=np.array(k,dtype=np.int32);l=np.array(L,dtype=np.int32);n=len(a)
 assert n==len(l) and n and min(k)>=2 and max(k)<=15 and min(L)>=0 and max(L)<=15
 ha=np.bincount(a,minlength=16);hl=np.bincount(l,minlength=16);t=np.arange(16)
 truth=1+np.minimum(a,l).mean();exp=1+float(hl@np.minimum.outer(t,t)@ha)/(n*n)
 g=np.random.Generator(np.random.PCG64(seed))
 sh=g.permuted(np.broadcast_to(a,(nperm,n)),axis=1)
 assert (sh.sum(1)==sum(a)).all() and np.all(np.sort(sh,axis=1)==np.sort(a))
 est=1+np.minimum(l,sh).mean(1)
 if n==1 or len(set(k))==1:assert truth==exp or abs(truth-exp)<1e-12
 return truth,exp,float(est.mean()),float(est.std(ddof=1)/math.sqrt(nperm))
def rows(m):
 items=panel()
 def h(*x):return digest('|'.join(map(str,(446,m,*x))).encode())
 base=sorted(items,key=lambda x:h('base',x['unit']))
 out=[]
 def add(x,tag,arm,r,first=''):
  d=x['dataset'];k=x['unit'];probe=tag.startswith('qual')
  out.append(dict(job_id=f'{m}_{tag}_{k}_{arm}_{r}',model=m,stage=tag,unit=k,dataset=d,stratum=x['stratum'],fold=x['fold'],gpu='0',method=arm,rep=str(r),seed=str(446+r) if arm in (SHUF,FULL) and tag=='timed' else '',first=first,cap='128' if probe else '4096'))
 for tag in ('qualAR','qualSD'):
  for key in ['qzero','qchain','qmix','q32','q8long','q32long']:
   d='32K' if key.startswith('q32') else '8K';x=dict(unit=key,dataset=d,fold='',stratum='qa')
   arms=['ar'] if tag=='qualAR' else [FULL,SHUF,STATIC,FORCE,'fixed'+str(FIX[m][d])]
   for a in arms:add(x,tag,a,0)
 for tag,a in [('AR','ar'),('force',FORCE),('cal',FULL)]:
  for x in base:add(x,tag,a,0)
 order={}
 for d,s in itertools.product(BANDS,['high','low']):
  group=sorted([x for x in items if (x['dataset'],x['stratum'])==(d,s)],key=lambda x:h('group',x['unit']))
  for j,x in enumerate(group):order[x['unit']]=j
 for rep in range(3):
  batch=base[rep*11:]+base[:rep*11];batch=batch if rep!=1 else batch[::-1]
  for x in batch:
   j=order[x['unit']];fixed='fixed'+str(FIX[m][x['dataset']])
   ctrl=[fixed,STATIC][::1 if j%4<2 else -1]
   if rep==0:add(x,'timed',ctrl[0],0)
   arms=[FULL,SHUF][::1 if (j+rep)%2==0 else -1]
   for arm in arms:add(x,'timed',arm,rep,arms[0])
   if rep==2:add(x,'timed',ctrl[1],0)
 assert len(out)==len(set(x['job_id'] for x in out))==388
 for d,s,r in itertools.product(BANDS,['high','low'],range(3)):
  assert sum(x['first']==x['method']==FULL and x['rep']==str(r) and x['stratum']==s and x['dataset']==d for x in out)==4
 return out
def expect(record,job,proto):
 assert record['assignment']==job and record['job_id']==job['job_id'] and record['protocol_sha']==proto and record['output_sha256']==ih(record['ids'])
 assert record['first_tokens']==1 and record['output_tokens']==len(record['ids'])==record['decode_tokens']+1
 assert record['limit']==int(job['cap']) and record['decode_seconds']>0 and record['ttft']>0
 assert abs(record['seconds']-record['ttft']-record['decode_seconds'])<1e-7
def cpu():
 assert perm([2,4],[1,4])[:2]==(3.5,3.)
 assert perm([3],[9])[0:2]==(4.,4.)
 assert not eligible(23,7) and eligible(24,7)
 for k in range(2,16):
  raw=[-1]*(k-2)+[k+15]
  moves=[-1]*(k-2)+[k]
  check_moves(raw,moves,k,False,True)
  check_moves([m+1 for m in range(1,k)],moves,k,True,False)
 xs=panel();z={r['unit']:r for r in xs}
 for x in xs:
  ds=sources(xs,x)
  assert all(z[u]['fold']!=x['fold'] and u!=x['unit'] for u in ds)
 a=shuffled([2,5,8],446,'9B','8K','x');assert all(sorted(a[i:i+3])==[2,5,8]for i in range(0,4095,3))
 j=dict(job_id='test',cap='4096');d=dict(assignment=j,job_id='test',protocol_sha='x',ids=[1,2],output_sha256=ih([1,2]),output_tokens=2,decode_tokens=1,first_tokens=1,limit=4096,seconds=3,ttft=1,decode_seconds=2)
 import tempfile
 with tempfile.TemporaryDirectory() as t:
  p=Path(t)/'test';same(p,d);t0=p.stat().st_mtime_ns;same(p,d);assert t0==p.stat().st_mtime_ns
  expect(rd(p),j,'x')
  for fn in [lambda:same(p,dict(d,ids=[2])),lambda:expect(dict(d,ids=[0,1]),j,'x'),lambda:check_moves([-1],[2],2,False,False),lambda:sources(xs[:-8],xs[0])]:
   try:fn()
   except (AssertionError,ValueError):continue
   raise AssertionError('bad fixture accepted')
 print('PASS CPU: tail, exact+1000, folds, plans, actions, corruption, resume')
if __name__=='__main__':cpu()

