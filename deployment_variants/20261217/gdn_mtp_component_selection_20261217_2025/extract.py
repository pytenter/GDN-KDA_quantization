"""Local trusted extraction. Only pseudonymous features, timings and digests leave private run/."""
from audit import *
import csv,gzip,statistics,itertools
from contextlib import contextmanager
from plan_selection import N,A,B,methods,internal,bands,actual,fast,hashfile
W=B/sys.argv[1]
OUT=A/'receipts';OUT.mkdir(exist_ok=True)
folds=read(W/'folds.json')
def first(x,y):
 return next((j for j,(a,b) in enumerate(zip(x,y),1) if a!=b),0 if len(x)==len(y)else min(len(x),len(y))+1)
def save(name,rows):
 it=iter(rows);a=next(it);p=OUT/(name+'.csv.gz')
 with p.with_suffix('.part').open('wb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0)as z:
  import io
  with io.TextIOWrapper(z,encoding='utf8')as tx:
   wr=csv.DictWriter(tx,fieldnames=list(a.keys()),lineterminator='\n')
   wr.writeheader();wr.writerows(itertools.chain([a],it))
 p.with_suffix('.part').replace(p)
def job(g,d,phase,rep=0):return W/'out'/f'{g}-{phase}-{d}-{rep}'
def keys(g):return sorted(k for k,v in folds.items() if v['group']==g)
def item(g,d,key,m,rep=0,phase='hi'):
 j=job(g,d,phase,rep)
 f=j/'requests'/f'early:{g}:{key}:{m}:{rep}.json'
 return read(f),read(j/'rounds'/f.name) if m!='ar' else []
def dup(ids):
 if len(ids)<4:return 0.
 return 1-len(set(zip(ids,ids[1:],ids[2:],ids[3:])))/(len(ids)-3)
def local(ids):
 import numpy as np
 x=np.array(ids);mark=np.zeros(len(x),bool)
 for k in range(4,min(33,len(ids)//2+1)):
  ok=np.cumsum(np.r_[0,x[k:]!=x[:-k]])
  for i in np.flatnonzero(ok[k:]==ok[:-k]):mark[i:i+2*k]=True
 return float(mark.mean())
def natural(g):
 cases=[];segments=[];checks=[];diff=[];rounds=[];rates=[];hist=[]
 for key in keys(g):
  def series():
   nonlocal rounds
   recs={}
   for rep in [0,1]:
    d=folds[key]['device']^rep
    ar,_=item(g,d,key,'ar',rep,'ar')
    for arm,real in dict(actual(g),ar='ar').items():
     x,v=item(g,d,key,real,rep,'ar' if arm=='ar' else 'hi');recs[arm,rep]=x
     base=dict(group=g,key=key,fold=folds[key]['fold'],arm=arm,physical=real,device=d,rep=rep)
     pos=first(ar['ids'],x['ids']);seq=x['ids'];K=sum(z['k']for z in v);acc=sum(min(z['accepted'],z['after']-z['before'])for z in v)
     cases.append(dict(**base,source=x['protocol'],input=x['input_sha256'],length=len(seq),out_sha=x['output_sha256'],N=x['decode_tokens'],T=x['decode_seconds'],seconds=x['seconds'],ttft=x['ttft'],first_packet=x['first_tokens'],stop=x['finish']['type'],cap=int(x['finish']['type']=='length'),ar_cap=int(ar['finish']['type']=='length'),first_vs_ar=pos,dup4=dup(seq),local=local(seq),rounds=len(v),K=K,L=acc,wasted=K-acc,reads=sum(len(z['actions'])+z.get('feedback_read',0)for z in v),checks=sum(len(z['actions'])for z in v),sync_ms=sum(z['sync_ns']for z in v)/1e6,clock=sum(z['wall_ns']for z in v)/1e9,non_emit=x.get('non_emitting_rounds',0),raw_sha=x.get('rounds_sha256','')))
     left=x['first_tokens'];clock=x['first_packet']
     for edge in [256,1024,2048,4096]:
      right,end=x['milestones'].get(str(edge),(len(seq),x['end']))
      if right>=len(seq):right,end=len(seq),x['end']
      if right>left:rates.append(dict(**base,end=edge,first=left+1,last=right,N=right-left,T=end-clock))
      left=right;clock=end
     for path,n in x['graph_histogram'].items():hist.append(dict(**base,path=path,cumulative=n))
     for j,z in enumerate(v):
      n=z['after']-z['before']
      yield dict(**base,i=j,before=z['before'],k=z['k'],L=min(n,z['accepted']),N=n,width=z['verify_width'],ns=z['wall_ns'],sync_ns=z['sync_ns'],switch_ns=z['switch_ns'],forward_ns=z['forward_wall_ns'],obs='|'.join(map(str,z['decisions'])),acts='|'.join(map(str,z['actions'])),feedback=z.get('feedback_read',0),gamma=z.get('gamma'),smooth=z.get('smooth'))
     for anchor in ('first','last'):
      for lo,hi in [(1,256),(257,1024),(1025,2048),(2049,4096)]:
       t=[z for z in v if lo<=(z['before']+1 if anchor=='first'else z['after'])<=hi]
       if t:segments.append(dict(**base,anchor=anchor,lo=lo,hi=hi,rounds=len(t),N=sum(z['after']-z['before']for z in t),clock=sum(z['wall_ns']for z in t)/1e9,K=sum(z['k']for z in t),checks=sum(len(z['actions'])for z in t),L=sum(min(z['accepted'],z['after']-z['before'])for z in t)))
   for arm in methods+['ar']:
    a,b=[recs[arm,r]for r in (0,1)]
    diff.append(dict(group=g,key=key,arm=arm,first=first(a['ids'],b['ids']),hash_equal=int(a['output_sha256']==b['output_sha256']),stop_equal=int(a['finish']==b['finish']),length_equal=int(len(a['ids'])==len(b['ids']))))
   for arm in ['lean','svip-tuned']:
    x,_=item(g,folds[key]['device'],key,arm,phase='highref');a=recs[arm,0]
    checks.append(dict(group=g,key=key,arm=arm,first=first(x['ids'],a['ids']),equal=int(x['ids']==a['ids']),stop_equal=int(x['finish']==a['finish'])))
  yield from series()
 assert len(cases)==1280
 for name,t in [('natural',cases),('segments',segments),('swap',diff),('origin',checks),('milestones',rates),('graphs',hist)]:save(g+'_'+name,t)
def fork(g):
 coverage=[];pairs=[];late=[];ids0=0
 for key in keys(g):
  d=folds[key]['device'];j=job(g,d,'highref')
  for src in ['lean','v3','svip-tuned']:
   x,r=item(g,d,key,src,phase='highref')
   seen=set()
   for p in (8,64,256,1024,1536,2048,3072,3840):
    pos=next((z['before']for z in r if z['before']>=p),None)
    why=x['finish']['type'] if pos is None else ('duplicate'if pos in seen else 'cap' if pos>4080 else 'ok')
    base=dict(group=g,key=key,device=d,source=src,plan=p,generated=pos)
    coverage.append(dict(**base,reason=why,length=len(x['ids'])))
    if why!='ok':continue
    seen.add(pos);ids0+=1
    u=read(j/'cross'/f'{g}-{key}-{src}-{pos}.json')
    for i in range(2):
     armmap={v['method']:v for v in u['rows'] if v['repeat']==i}
     rr={a:armmap[m]for a,m in actual(g).items()}
     for a,v in rr.items():
      final=v['decisions'][-1]if v['decisions']else 0
      n=next((h for h,t in enumerate(v['output'],1) if t in (248044,248046)),v['n'])
      yield dict(**base,arm=a,rep=i,order=v['order'],k=v['k'],N=n,L=min(n,v['n']-1),T=v['wall_ns']/1e9,raw_N=v['n'],width=v['verify_width'],checks=len(v['actions']),reads=v['reads'],sync_ms=v['sync_ns']/1e6,actions='|'.join(map(str,v['actions'])),visited='|'.join(map(str,v['decisions'])),final=final,prefix=u['prefix'],state=u['state'],snapshot=u['snapshot'],pages=u['prefix_pages'],seed=u['seed_hash'],fold_ring=u['ring0'][2],draft=ids(v['cand']),output=ids(v['output'][:n]),terminal=int(v['output'][n-1]in(248044,248046)),gamma=u['dv_state'][0] if a=='dv'else None,smooth=u['dv_state'][1] if a=='dv'else None)
     if i:continue
     for a,b in itertools.combinations(methods,2):
      v,w=rr[a],rr[b]
      ca,cb=v['cand'][1:],w['cand'][1:];a1,b1=v['output'],w['output']
      def common(t,q):return t[:min(len(t),len(q))]==q[:min(len(t),len(q))]
      pairs.append(dict(**base,a=a,b=b,nested=int(common(ca,cb)),compatible=int(common(a1,b1)),same_candidates=int(ca==cb),same_output=int(a1==b1),first_cand=first(ca,cb),first_out=first(a1,b1)))
 save(g+'_coverage',coverage);save(g+'_flags',pairs)
 assert ids0>0
def diag(g):
 for d in range(2):
  for f in sorted((job(g,d,'cost')/'cross').glob('*.json')):
   x=read(f)
   for v in x['rows']:
    stages=collections.Counter()
    for name,t in v.get('stages',[]):stages[name]+=t
    yield dict(group=g,key=x['key'],device=d,plan=x['plan'][0],prefix=x['prefix'],arm='fast' if v['method']==fast(g)else v['method'],variant=v['variant'],rep=v['repeat'],events=int(v['events']),equal=int(v['equal']),k=v['k'],N=v['n'],L=v['n']-1,wasted=v['k']-v['n']+1,ms=v['wall_ns']/1e6,sync_ms=v['sync_ns']/1e6,reads=v['reads'],checks=len(v['actions']),last=v['decisions'][-1] if v['decisions'] else 0,draft=ids(v['cand']),output=ids(v['output']),**{s:stages.get(s)for s in ['feature','predict','draft_total','target_verify','draft_extend']})
if __name__=='__main__':
 for g in sys.argv[2:] or bands:
  for name,jobinfo in read(W/'tasks.json').items():
   if jobinfo['band']==g:
    assert read(W/(name+'.rc.json'))['code']==0
    assert audit(W,name)=={k:v for k,v in read(W/'out'/name/'checked.json').items()if k!='r0_match'}
  save(g+'_prefix',fork(g));save(g+'_cost',diag(g));save(g+'_rounds',natural(g))
