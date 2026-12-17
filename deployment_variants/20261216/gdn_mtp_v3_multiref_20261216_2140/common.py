from pathlib import Path
import csv,json,sys,os,math,hashlib,collections,statistics,itertools
import numpy as np
from array import array
M=Path(__file__).resolve().parent;root=M.parents[2];X=root/'run'/M.name;Y=root/'results'/M.name
old='gdn_mtp_v3_gpu_pilot_20261216';R=X.parent/old;Z=Y.parent/old
groups=['speed8','speed32']
dynamic='lean late stride noadd last linear stats double v3 svip-rule svip-tuned topgate'.split()
fixed=['fixed'+str(k) for k in range(1,16)];arms=dynamic+fixed
hi='lean stride stats double v3 svip-rule svip-tuned fixed5 fixed6'.split()
refs='lean v3 svip-tuned'.split()
quality='lean stats double v3 svip-tuned ar'.split()
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
tag=lambda t:sha(('446|'+str(t)).encode())
digest=lambda ids:sha(array('I',ids).tobytes())
def store(p,o):
 p.parent.mkdir(parents=True,exist_ok=True)
 t=p.with_suffix('.part');t.write_text(json.dumps(o,ensure_ascii=False,separators=(',',':'),allow_nan=False,default=lambda i:i.tolist())+'\n');t.replace(p)
def save(filename,rows):
 rows=list(rows)
 if not rows:return
 p=Y/(filename+'.csv')
 with p.with_suffix('.part').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)),lineterminator='\n')
  w.writeheader();w.writerows(rows)
 p.with_suffix('.part').replace(p)
def groupby(rows,*ks):
 a=collections.defaultdict(list)
 for r in rows:a[tuple(r[k] for k in ks)].append(r)
 return a
def first(a,b):return next((i+1 for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b))+1 if len(a)!=len(b) else 0)
def interval(v):return list(map(float,np.quantile(v,[.025,.975])))
def weights(n):
 return np.random.default_rng(446).multinomial(n,[1/n]*n,10000)
def pairs(a,b):
 # N,T rows, by source-independent original prompt.
 a=np.array(a,float);b=np.array(b,float);W=weights(len(a));v=a[:,0]/a[:,1]/(b[:,0]/b[:,1])
 r=lambda x:x[...,0]/x[...,1]
 d=r(W@a);e=r(W@b);l,u=interval(d/e);dl,du=interval(d-e)
 ra=r(a.sum(0));rb=r(b.sum(0))
 return dict(n=len(a),a_tps=ra,b_tps=rb,ratio=ra/rb,lo=l,hi=u,diff=ra-rb,dl=dl,du=du,med=np.median(v),wins=sum(v>1),ties=sum(v==1),loss=sum(v<1))
def natural(folder,stage,ps):
 res=[]
 for fn in sorted(folder.glob(stage+'-*/requests/*.json')):
  r=read(fn); k=r['key'];m=r['method'];rep=r['repeat'];ids=r['ids'];d=int(fn.parents[1].name.split('-')[1])
  assert digest(ids)==r['output_sha256'] and len(ids)==r['output_tokens'] and ps[k]['input_sha256']==r['input_sha256']
  assert r['decode_tokens']==len(ids)-r['first_tokens'] and abs(r['seconds']-r['ttft']-r['decode_seconds'])<1e-7 and r['finish']['type'] in ('length','stop')
  if m!='ar':
   raw=fn.parents[1]/'rounds'/fn.name; assert sha(raw.read_bytes())==r['rounds_sha256'];logs=read(raw);p=r['first_tokens'];assert p==1
   for z in logs:
    assert z['before']==p and p<z['after']<=p+z['k']+1 and z['verify_width']==z['k']+1 and z['graph']
    p=z['after']
   assert len(logs)==r['rounds'] and p==len(ids)
  res.append(dict(key=k,group=r['group'],m=m,rep=rep,device=d,ids=ids,n=r['decode_tokens'],t=r['decode_seconds'],first=r['first_tokens'],length=len(ids),finish=r['finish']['type'],ttft=r['ttft'],seconds=r['seconds'],h=r['output_sha256'],dup=1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/max(len(ids)-3,1),rounds=r.get('rounds'),input_sha256=r['input_sha256']))
 assert len(res)==len(groupby(res,'key','m','rep'));return res
def decompose(rows,prefix,comparators):
 ds=[];details=[];omit=[];compare=[];picks={};tops=[];roll=[]
 for (g,),s in groupby(rows,'group').items():
  keys=sorted(set(r['key'] for r in s))
  for (m,),u in groupby(s,'m').items():
   t=sum(x['t']for x in u);n=sum(x['n']for x in u);nr=sum(x['rounds'] or 0 for x in u)
   roll.append(dict(group=g,m=m,prompts=len(keys),samples=len(u),N=n,T=t,tps=n/t,nt=n/nr if nr else None,ms=t*1000/nr if nr else None,first=np.mean([x['ttft']for x in u]),req_s=np.mean([x['seconds']for x in u]),length=np.mean([x['length']for x in u]),cap=sum(x['finish']=='length' for x in u),repeat4=np.mean([x['dup']for x in u])))
  for c in comparators:
   h=dict(group=g,b=c);ab=[groupby([x for x in s if x['m']==m],'key') for m in ['lean',c]]
   def nt(l):return [sum(r[z] for r in l) for z in ['n','t']]
   a,b=[np.array([nt(t[k,])for k in keys])for t in ab]
   w=a[:,1]/a[:,1].sum();v=b[:,1]/b[:,1].sum();r=a[:,0]/a[:,1];q=b[:,0]/b[:,1]
   within=(w+v)*(r-q)*.5;wt=(r+q)*(w-v)*.5
   W=weights(len(a));wv=W*w;wv/=wv.sum(1)[:,None];vv=W*v;vv/=vv.sum(1)[:,None]
   ci=interval((wv+vv)@((r-q)*.5));cj=interval((wv-vv)@((r+q)*.5))
   stat=pairs(a,b);assert abs(within.sum()+wt.sum()-stat['diff'])<1e-10
   buf=[]
   for i,k in enumerate(keys):
    l,j=[sorted(t[k,],key=lambda y:y['rep']) for t in ab]
    assert [(x['device'],x['rep'])for x in l]==[(x['device'],x['rep'])for x in j]
    div=[first(x['ids'],y['ids'])for x,y in zip(l,j)]
    u=dict(**h,key=k,within=within[i],wt=wt[i],total=wt[i]+within[i],ra=r[i],rb=q[i],wa=w[i],wb=v[i],div=div[0],same=div.count(0),common=sum(x==0 or x>min(y['length'],z['length']) for x,y,z in zip(div,l,j)),reps=len(div))
    for arm,L in zip('ab',[l,j]):
     u.update({arm+'_'+z:np.mean([x[z] for x in L])for z in ('length','dup')});u[arm+'_stop']='/'.join(x['finish']for x in L)
    buf.append(u);keep=np.arange(len(a))!=i
    omit.append(dict(**h,key=k,**pairs_point(a[keep],b[keep])))
   details+=buf
   d=dict(**h,**stat,within=within.sum(),within_lo=ci[0],within_hi=ci[1],wt=wt.sum(),wt_lo=cj[0],wt_hi=cj[1],macro_a=r.mean(),macro_b=q.mean(),same=sum(t['same']for t in buf),common=sum(t['common']for t in buf),count=sum(t['reps']for t in buf));ds.append(d)
   for sign in [1,-1]:
    tops.extend(dict(direction=sign,**y)for y in sorted((x for x in buf if sign*x['total']>0),key=lambda t:-sign*t['total'])[:5])
   for device in [0,1]:
    kk=[k for k in keys if any(x['device']==device for x in ab[0][k,])]
    if kk:compare.append(dict(**h,device=device,**pairs(*[np.array([nt([x for x in t[k,] if x['device']==device])for k in kk]) for t in ab])))
   if c=='v3':
    pool=sorted([u for u in buf if u['div']>=2],key=lambda x:(x['div'],tag(x['key'])))
    for u in pool[:4]+pool[-4:]:picks[u['key']]=u['div']
    print(g,stat,'within',within.sum(),'time',wt.sum())
 for fname,t in [('pairs',ds),('prompts',details),('extreme',tops),('omit',omit),('device',compare),('natural',roll),('receipts',({k:v for k,v in r.items() if k!='ids'}for r in rows))]:save(prefix+'_'+fname,t)
 return picks
def pairs_point(a,b):
 x,y=[t[:,0].sum()/t[:,1].sum() for t in [a,b]]
 return dict(ra=x,rb=y,ratio=x/y)
