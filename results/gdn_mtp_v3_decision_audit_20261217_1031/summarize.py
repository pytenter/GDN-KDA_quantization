"""No access to private artifacts. Run on a directory with the de-identified CSVs."""
from pathlib import Path
import math,statistics,itertools,csv,json,sys,gzip,collections,functools
import numpy as np
R=Path(sys.argv[1]).resolve()
meta=json.loads((R/'methods.json').read_text())
folds=json.loads((R/'folds.json').read_text())
def load(name):
 p=R/(name+'.csv')
 if not p.exists():return []
 with p.open()as f:return list(csv.DictReader(f))
def save(name,rows):
 if not rows:return
 p=R/(name+'.csv')
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
  w.writeheader();w.writerows(rows)
def by(rows,*keys):
 d=collections.defaultdict(list)
 for x in rows:d[tuple(x[k] for k in keys)].append(x)
 return d
def mean(seq):return np.mean(list(seq),axis=0)
def ratio(a,b):return a/b if b else None
def speed(v):return v[...,0]/v[...,1]
def interval(v):return np.quantile(v,[.025,.975])
@functools.lru_cache(40)
def weights(n):return np.random.default_rng(446).multinomial(n,np.ones(n)/n,10000).astype('d')
def match(a,b):
 assert a.keys()==b.keys() and a
 keys=sorted(a);x=np.array([a[k]for k in keys]);y=np.array([b[k]for k in keys])
 W=weights(len(keys));u=x.sum(0);v=y.sum(0);pair=speed(x)/speed(y)
 r=speed(u)/speed(v);boot=speed(W@x)/speed(W@y)
 low,high=interval(boot)
 lose=(pair<1).sum();win=(pair>1).sum()
 z=dict(prompts=len(keys),tps_A=speed(u),tps_B=speed(v),ratio=r,change=100*(r-1),lo=100*(low-1),hi=100*(high-1),median=np.median(pair),wins=win,ties=len(keys)-lose-win,losses=lose)
 if len(keys)>1:
  leave=speed(u-x)/speed(v-y);z.update(omit_min=leave.min(),omit_max=leave.max())
 if u.size>2:z.update(k_gap=(u[2]-v[2])/len(keys),delta_N=(u[0]-v[0])/len(keys),delta_ms=1e3*(u[1]-v[1])/len(keys))
 return z
def aggregate(rows,fields):
 return {k:np.array([math.fsum(float(r[f])for r in v)for f in fields]) for (k,),v in by(rows,'key').items()}
A='lean';S='svip-tuned';C='v3';PLUS='svip-plus';MIN2='svip-min2';MIN3='svip-min3'
ab=[S,PLUS,'fast','match',C,'dev',MIN2,MIN3,'linear','noadd','c4']
fx=['fixed'+str(j)for j in range(1,16)]
costs=[('c4','c4no'),('linear','linno'),(A,'noadd')]
diffs=[(A,b)for b in ab]+[(x,y)for x,y in costs if x!=A]+[(x,y)for z in zip(*costs)for x,y in itertools.combinations(z[::-1],2) if (x,y)not in [(A,'linear'),(A,'c4')]]+[('c4no','risk')]
D=collections.defaultdict(list)
def add(t,**row):D[t].append(row)
def nat(g):
 req=load(g+'_requests')
 if not req:return
 picks=json.loads((R/(g+'_chosen.json')).read_text())
 raw={(r['key'],int(r['rep']),r['arm']):r for r in req};assert len(raw)==len(req)
 arm=meta['natural'];series=collections.defaultdict(dict)
 for (k,i,m),x in raw.items():
  assert x['input_sha']==folds[k]['input_sha256'] and int(x['device'])==(folds[k]['device']+i)%2
  assert int(x['length'])==int(x['first'])+int(x['N']) and abs(float(x['T'])+float(x['ttft'])-float(x['seconds']))<1e-6
  for n,t in picks[k].items():
   if t==m:series[n][k,i]=dict(x,logical=n)
 for m in arm:
  for k in sorted(picks):
   x,y=series[m][k,0],series[m][k,1]
   assert x['device']!=y['device']
   add('swap',group=g,key=k,arm=m,output_same=int(x['out_sha']==y['out_sha']),stop_same=int(x['stop']==y['stop']),length_same=int(x['length']==y['length']),delta_seconds=float(y['T'])-float(x['T']),tps0=float(x['N'])/float(x['T']),tps1=float(y['N'])/float(y['T']))
 def sub(m,keys):
  selected=[r for (k,i),r in series[m].items() if k in keys];return aggregate(selected,['N','T'])
 keys=set(picks);assert len(keys)==32
 for m in arm:
  assert len(series[m])==64
  for dev in ['both','0','1']:
   rows=[r for r in series[m].values() if dev=='both' or r['device']==dev]
   def total(f):return math.fsum(float(r[f]) for r in rows)
   n,t,b=map(total,('N','T','rounds'));q=len(rows)
   add('natural',group=g,arm=m,device=dev,requests=q,prompts=len(set(x['key']for x in rows)),N=n,T=t,tps=n/t,rounds=b,ms=1000*t/b,commit=n/b,k=total('K')/b,waste=(total('K')-total('accepted'))/b,checks=total('checks')/b,reads=total('reads')/b,ttft=total('ttft')/q,seconds=total('seconds')/q,length=total('length')/q,cap=total('cap'),cap_rate=total('cap')/q,repeat4=total('dup4')/q,adj=total('adj')/q,clock=total('clock'),residual=total('residual'))
 for a,b in diffs:
  if b not in series or a not in series:continue
  for dev in ['both','0','1']:
   agg=lambda m:aggregate([r for r in series[m].values() if dev=='both' or r['device']==dev],['N','T'])
   v,w=agg(a),agg(b)
   add('natural_pairs',group=g,device=dev,a=a,b=b,**match(v,w))
   if dev=='both':
    for k in sorted(keys):
     add('prompt_pairs',group=g,scope='natural',a=a,b=b,key=k,N1=v[k][0],T1=v[k][1],N2=w[k][0],T2=w[k][1],ratio=speed(v[k])/speed(w[k]),omit=speed(sum(v.values())-v[k])/speed(sum(w.values())-w[k]))
 if S not in series:return
 def cap(m,k):return any(int(series[m][k,j]['cap'])for j in (0,1))
 ta=sum(x[1] for x in sub(A,keys).values());ts=sum(x[1]for x in sub(S,keys).values())
 allA,allS=sub(A,keys),sub(S,keys)
 wa=sum(v[0]for v in allA.values());ws=sum(v[0]for v in allS.values())
 for i in ('EOS','A_cap','S_cap','both_cap','any_cap','AR_cap','AR_EOS','all'):
  use={k for k in keys if i==['EOS','A_cap','S_cap','both_cap'][cap(A,k)+2*cap(S,k)] or i=='all' or (i=='any_cap' and (cap(A,k) or cap(S,k))) or (i.startswith('AR_') and (int(series[A][k,0]['ar_cap'])==int(i=='AR_cap')))}
  if not use:add('termination',group=g,scope=i,prompts=0);continue
  v,w=sub(A,use),sub(S,use);x,y=sum(v.values()),sum(w.values())
  add('termination',group=g,scope=i,A_tokens=x[0]/wa,S_tokens=y[0]/ws,A_time=x[1]/ta,S_time=y[1]/ts,A_repeat=statistics.mean(float(r['dup4'])for (k,j),r in series[A].items() if k in use),S_repeat=statistics.mean(float(r['dup4'])for (k,j),r in series[S].items() if k in use),**match(v,w))
 within=shift=0
 for k in sorted(keys):
  a,b=allA[k],allS[k];ra=speed(a);rb=speed(b);u=a[1]/ta;v=b[1]/ts
  p=(ra-rb)*(u+v)/2;q=(ra+rb)*(u-v)/2
  add('decomposition',group=g,key=k,rateA=ra,rateS=rb,wA=u,wS=v,within=p,time_share=q,total=p+q)
  within+=p;shift+=q
 assert abs(wa/ta-ws/ts-within-shift)<1e-8
 add('decomposition',group=g,key='total',within=within,time_share=shift,total=within+shift)
 pieces=load(g+'_segments');t={}
 for (m,k,r,sense),v in by(pieces,'arm','key','rep','anchor').items():
  x=raw[k,int(r),m];assert sum(int(a['N'])for a in v)==int(x['N'])
  assert math.isclose(math.fsum(float(a['clock']) for a in v),float(x['clock']),abs_tol=1e-7)
  for logical,tgt in picks[k].items():
   if tgt==m:
    for a in v:t.setdefault((logical,sense,a['period']),[]).append(a)
 for (m,sense,l),rows in sorted(t.items()):
  def val(x):return sum(float(z[x])for z in rows)
  b=val('rounds');n=val('N');T=val('clock')
  add('segment_summary',group=g,arm=m,anchor=sense,period=l,prompts=len(set(v['key'] for v in rows)),requests=len(rows),N=n,T=T,tps=n/T,rounds=b,k=val('K')/b,commit=n/b,accepted=val('accepted')/b,checks=val('checks')/b,cap=val('cap'),dup4=val('dup4')/len(rows),adj=val('adj')/len(rows))
 for sense in ['start','end']:
  running=0.0
  for l in ['1','2','3','4']:
   va,vb=(aggregate(t.get((m,sense,l),[]),['N','clock'])for m in [A,S]);both=va.keys()&vb.keys()
   if both:add('segment_pairs',group=g,anchor=sense,period=l,**match({k:va[k] for k in both},{k:vb[k]for k in both}))
   x=sum(va.values());y=sum(vb.values())
   delta=x[0]/ta-y[0]/ts
   first=(speed(x)-speed(y))*(x[1]/ta+y[1]/ts)/2
   second=(speed(x)+speed(y))*(x[1]/ta-y[1]/ts)/2
   assert abs(first+second-delta)<1e-7
   running+=delta
   add('segment_mix',group=g,anchor=sense,period=l,n_A=len(va),n_S=len(vb),A_N=x[0],S_N=y[0],A_share=x[0]/wa,S_share=y[0]/ws,A_clock=x[1]/ta,S_clock=y[1]/ts,within_segment=first,weight_shift=second,net=delta)
  assert abs(running-wa/ta+ws/ts)<1e-7
def point(g):
 file=R/(g+'_points.csv.gz')
 if not file.exists():return
 picks=json.loads((R/(g+'_chosen.json')).read_text())
 raw={}
 with gzip.open(file,'rt') as f:
  for r in csv.DictReader(f):
   key=r['key'];assert r['group']==g and int(r['fold'])==folds[key]['fold']
   ident=(key,r['source'],int(r['plan']),int(r['rep']))
   for n in 'k N L checks reads fill forced15 last_check width'.split():r[n]=int(r[n])
   assert r['width']==r['k']+1
   r['T']=float(r['T']);d=raw.setdefault(ident,{})
   assert r['arm'] not in d;d[r['arm']]=r
 present=collections.Counter((k,p)for k,s,p,i in raw)
 for (k,s,p,i),v in raw.items():
  assert set(v)==set(meta['methods']) and len({(r['prefix'],r['state'],r['seed'],r['pages']) for r in v.values()})==1
  for name in ['fast','dev','match']:v[name]=v[picks[k][name]]
  for m in v:
   if i==1:assert all(v[m][z]==raw[k,s,p,0][m][z] for z in ('moves','observed','candidate','output','k','N'))
 for s in ['all',A,C,S]:
  for p in [8,64,256,1024,1536,2048,3072,3840]:
   r=[(k,u)for k,u,j,i in raw if j==p and i==0 and ((s=='all' and present[k,p]==6)or u==s)]
   add('availability',group=g,source=s,plan=p,starts=len(r),prompts=len(set(t[0] for t in r)))
 # Recheck each selection with held-out prompts removed, using the exported rows alone.
 import hashlib
 for row in load(g+'_selection'):
  fold=int(row['fold']);m=row['arm']
  for field in ['train','test']:
   group=sorted(k for k in picks if (folds[k]['fold']==fold)==(field=='test'))
   assert row[field]==hashlib.sha256(('446|'+'|'.join(group)).encode()).hexdigest()
   stat=[]
   for k in group:
    history=[v for (key,s,p,i),v in raw.items() if key==k and p<=1024 and present[k,p]==6]
    if history:stat.append(mean([v[m]['N'],v[m]['T'],v[m]['k'],v[A]['k']] for v in history))
   n,t,d,a=mean(stat)
   if field=='train':
    for x,y in [(n/t,row['tps']),(a,row['A']),(d,row['k']),(d-a,row['gap'])]:assert abs(x-float(y))<1e-8
   elif row['selected']=='True':
    assert abs(d-float(row['test_k']))<1e-8 and abs(a-float(row['test_A']))<1e-8 and all(picks[k][row['rule']]==m for k in group)
 for scope in ['primary','extended','all','source_A','source_C','source_S']:
  ev={idx:v for idx,v in raw.items() if (scope=='all' or (scope.startswith('source_') and idx[1]=={'source_A':A,'source_C':C,'source_S':S}.get(scope)) or (scope in ['primary','extended'] and present[idx[0],idx[2]]==6 and (scope=='extended' or idx[2]<=1024)))}
  agg={};blocks=by([dict(key=t[0],index=t) for t in ev],'key')
  for m in meta['methods']+['fast','match','dev']:
   def vec(r):return [r[c]for c in ['N','T','k','L','checks','reads']]
   v={k:mean(vec(ev[r['index']][m]) for r in group)for (k,),group in blocks.items()};agg[m]=v
   n,t,k,l,c,d=mean(v.values());plain=sum((np.array(vec(row[m])) for row in ev.values()))
   add('prefix',group=g,scope=scope,arm=m,prompts=len(v),starts=len(ev)//2,N=n,T=t,k=k,accepted=l,checks=c,reads=d,tps=n/t,ms=t*1000,raw_tps=speed(plain),total_n=plain[0],total_t=plain[1])
  for a,b in diffs:
   x,y=agg[a],agg[b];p=match(x,y)
   add('prefix_pairs',group=g,scope=scope,a=a,b=b,starts=len(ev)//2,path_agreement=statistics.mean(int(v[a]['moves']==v[b]['moves'] and v[a]['observed']==v[b]['observed'] and v[a]['k']==v[b]['k'])for v in ev.values()),agreement=statistics.mean(int(v[a]['k']==v[b]['k']) for v in ev.values()),**p)
   if scope in ('primary','extended'):
    for k in sorted(x):
     add('prompt_pairs',group=g,scope=scope,key=k,a=a,b=b,N1=x[k][0],T1=x[k][1],N2=y[k][0],T2=y[k][1],ratio=speed(x[k])/speed(y[k]))
  if scope not in ('primary','extended'):continue
  for (a,b),(c,d) in itertools.combinations(costs,2):
   mat=[np.array([agg[m][k][:2] for k in sorted(agg[m])])for m in [a,b,c,d]]
   W=weights(len(mat[0]));v=[speed(W@t)for t in mat]
   vals=[speed(t.sum(0))for t in mat]
   z=v[0]-v[1]-v[2]+v[3];lo,hi=interval(z)
   add('interaction',group=g,scope=scope,a=a,b=b,c=c,d=d,delta=vals[0]-vals[1]-vals[2]+vals[3],lo=lo,hi=hi)
  acts=[]
  for (k,src,p,i),v in ev.items():
   if i:continue
   a,s=v[A],v[S];delta=a['k']-s['k'];nextv=ev[k,src,p,1]
   acts.append(dict(key=k,source=src,plan=p,class_k='short' if delta<0 else 'same' if not delta else 'one' if delta==1 else 'more',one_two=s['k']==1 and a['k']==2,dN=a['N']-s['N'],dt=500*(a['T']-s['T']+nextv[A]['T']-nextv[S]['T']),dcheck=a['checks']-s['checks'],fill=a['fill'],forced15=a['forced15'],last=a['last_check']))
   for m in [A,S,'match','fast',PLUS,MIN2,MIN3]:
    y=v[m]
    add('depths',group=g,scope=scope,key=k,source=src,plan=p,arm=m,k=y['k'],fill=y['fill'],at=y['last_check'],forced15=y['forced15'])
  for label in ['short','same','one','more','one_two','all']:
   z=[t for t in acts if t['class_k']==label or label=='all' or label=='one_two' and t['one_two']]
   a=dict(group=g,scope=scope,category=label,n=len(z))
   if z:a.update(positive=statistics.mean(int(t['dN']>0)for t in z),same=statistics.mean(int(t['dN']==0) for t in z),negative=statistics.mean(int(t['dN']<0)for t in z),dN=statistics.mean(t['dN'] for t in z),ms=statistics.mean(t['dt'] for t in z),checks=statistics.mean(t['dcheck']for t in z),fill=sum(t['fill']for t in z),forced15=sum(t['forced15']for t in z))
   add('actions',**a)
  for label in ['strict','no_single','all']:
   allocation(g,scope,label,ev)
def translated(k,total):
 lo,hi=-15.,15.
 for _ in range(60):
  d=(lo+hi)/2
  if np.clip(k+d,1,15).sum()<total:lo=d
  else:hi=d
 u=np.clip(k+(lo+hi)/2,1,15)
 assert abs(u.sum()-total)<1e-6
 return u
def allocation(g,scope,mode,ev):
 tested=[A,S,PLUS,MIN2,MIN3,'match','fast']
 blocks=collections.defaultdict(list);excluded=collections.Counter()
 for (k,s,p,i),v in ev.items():
  r=v[A];why=[]
  if int(r['terminal']):why.append('terminal')
  for fld in ['nested','compatible','consistent_L']:
   if not int(r[fld]):why.append(fld)
  if not all(int(v[m]['matched'])for m in tested):why.append('selected_k')
  excluded.update(why)
  if mode!='all' and why:continue
  blocks[k,s,i].append((p,v))
 single=sum(len(v)==1 for v in blocks.values())
 add('strict',group=g,scope=scope,mode=mode,raw=len(ev),retained=sum(len(r)for r in blocks.values()if mode!='no_single' or len(r)>1),blocks=len(blocks),single=single,**excluded)
 rows=[]
 for (key,s,i),points in sorted(blocks.items()):
  vs=[q for p,q in sorted(points)];l=len(vs)
  if mode=='no_single' and l==1:continue
  mat=np.array([[[r[m]['N'],r[m]['T']]for m in fx]for r in vs]);idx=np.arange(l)
  def addline(m,t,n,y):
   row=dict(group=g,scope=scope,mode=mode,key=key,source=s,rep=i,arm=m,kind=t,points=l,K=n,N=y[0],T=y[1])
   rows.append(row);D['budget_blocks'].append(row)
  for m in tested:
   k=np.array([v[m]['k'] for v in vs]);addline(m,'live',k.sum(),np.sum([[v[m]['N'],v[m]['T']] for v in vs],axis=0))
   addline(m,'lookup',k.sum(),mat[idx,k-1].sum(0))
  a=np.array([v[A]['k'] for v in vs]);s0=np.array([v[S]['k'] for v in vs])
  u=translated(s0,a.sum());j=np.floor(u).astype(int);w=(u-j)[:,None]
  addline('shiftS','offline',u.sum(),((1-w)*mat[idx,j-1]+w*mat[idx,np.minimum(14,j)]).sum(0))
  prob=np.bincount(a-1,minlength=15)/l
  addline('shuffleA','offline',a.sum(),(mat*prob[None,:,None]).sum((0,1)))
 if not rows:return
 agg={}
 for (m,t),v in by(rows,'arm','kind').items():
  prompts={k:sum(np.array([r['N'],r['T'],r['K']])for r in q)/sum(r['points'] for r in q)for (k,),q in by(v,'key').items()}
  agg[m,t]=prompts;z=mean(prompts.values())
  add('budget',group=g,scope=scope,mode=mode,arm=m,kind=t,prompts=len(prompts),points=sum(r['points']for r in v),K=sum(r['K']for r in v),N=z[0],T=z[1],tps=speed(z),k=z[2])
 for m in tested[1:]+['shiftS','shuffleA']:
  offline=m in ['shiftS','shuffleA']
  lookup=match(agg[A,'lookup'],agg[m,'offline' if offline else 'lookup'])
  diff=lookup['tps_A']-lookup['tps_B'];extra={}
  if not offline:
   dyn=match(agg[A,'live'],agg[m,'live'])
   left=dyn['tps_A']-lookup['tps_A'];right=dyn['tps_B']-lookup['tps_B']
   live=dyn['tps_A']-dyn['tps_B']
   assert abs(live-diff-left+right)<1e-8
   extra=dict(live=live,overhead=left-right,A_penalty=left,X_penalty=right,live_change=dyn['change'],live_lo=dyn['lo'],live_hi=dyn['hi'])
  else:assert abs(lookup['k_gap'])<1e-6
  add('budget_pairs',group=g,scope=scope,mode=mode,b=m,lookup_delta=diff,**lookup,**extra)
def cost(g):
 cost=load(g+'_cost_raw')
 if not cost:return
 for (m,),r in by(cost,'m').items():
  assert all(x['equal']=='True' for x in r)
  g0=by([q for q in r if q['events']=='0'],'key','plan','repeat')
  for a,b in [('segment','plain'),('empty','segment'),('device','segment'),('online','empty'),('online','device'),('online','plain')]:
   paired=collections.defaultdict(list)
   for (key,plan,rep),z in g0.items():
    assert len(z)==5 and len({(q['prefix'],q['k'],q['n'])for q in z})==1
    y={q['mode']:float(q['ms']) for q in z}
    paired[key].append(y[a]-y[b])
   keys=sorted(paired)
   v=np.array([[sum(paired[k]),len(paired[k])]for k in keys])
   l,h=interval(speed(weights(len(keys))@v))
   add('cost_pairs',group=g,arm=m,a=a,b=b,prompts=len(keys),pairs=len(g0),delta_ms=speed(v.sum(0)),lo=l,hi=h)
  for (mode,),q in by(r,'mode').items():
   timed=[x for x in q if x['events']=='0'];ev=[x for x in q if x['events']=='1']
   add('cost',group=g,arm=m,mode=mode,repeats=len(timed),events=len(ev),ms=statistics.mean(float(x['ms'])for x in timed),sync_ms=statistics.mean(float(x['sync'])for x in timed),**{k:statistics.mean(float(x[k]) for x in ev)for k in ev[0] if k.startswith('gpu_')})
for g in ['speed32','speed8']:
 for label0 in ['selection','coverage','requests','divergence','audit','on_off','width','dedup']:
  D[label0].extend(load(g+'_'+label0))
 point(g);nat(g);cost(g)
for (g,scope,m),rows in by(D['depths'],'group','scope','arm').items():
 for j in range(1,16):
  add('histogram',group=g,scope=scope,arm=m,k=j,count=sum(t['k']==j for t in rows),share=statistics.mean(int(t['k']==j) for t in rows),add_at_m=sum(t['fill'] and t['at']==j for t in rows))
for (g,scope),t in by(D['prompt_pairs'],'group','scope').items():
 for (a,b),q in by(t,'a','b').items():
  x=np.array([[r['N1'],r['T1'],r['N2'],r['T2']]for r in q])
  R1=x[:,0]/x[:,1];R2=x[:,2]/x[:,3];wa=x[:,1]/x[:,1].sum();wb=x[:,3]/x[:,3].sum()
  for r,s1,s2,u,v in zip(q,R1,R2,wa,wb):
   r.update(rate1=s1,rate2=s2,weight1=u,weight2=v,net=s1*u-s2*v)
for (g,),t in by(D['swap'],'group').items():
 for (arm,),r in by(t,'arm').items():
  add('swap_summary',group=g,arm=arm,prompts=len(r),same=sum(x['output_same']for x in r),same_stop=sum(x['stop_same']for x in r),same_length=sum(x['length_same']for x in r))
for (g,),v in by(D['coverage'],'group').items():
 for (p,s,why),q in by(v,'plan','source','reason').items():
  add('coverage_totals',group=g,plan=p,source=s,reason=why,n=len(q))
 for x in v:
  if x['reason']!='ok':add('missing',**x)
for (g,),v in by(D['divergence'],'group').items():
 for rep in ['0','1']:
  ds=[x for x in v if x['rep']==rep];p=[x for x in ds if x['equal']=='0']
  add('first_split',group=g,rep=rep,keys=len(ds),changed=len(p),median=statistics.median(int(x['first']) for x in p) if p else None,by256=sum(int(x['first'])<=256 for x in p),by1024=sum(int(x['first'])<=1024 for x in p),same_start=sum(x['A_before']==x['S_before']for x in p),different_width=sum(x['A_width']!=x['S_width']for x in p),A_previous_repeat=sum(x['A_already_repeated']=='1'for x in p),S_previous_repeat=sum(x['S_already_repeated']=='1'for x in p))
def historic():
 if not (R/'old_P3_raw.csv.gz').exists():return
 def data(code):
  with gzip.open(R/('old_'+code+'.csv.gz'),'rt') as f:return list(csv.DictReader(f))
 raw=data('P3_raw');nat=data('P3_receipts')
 assert len(raw)==13266 and len(nat)==1152
 p0=json.loads((R/'P0.json').read_text())
 table=by(data('P1_raw'),'key','source','rep','plan')
 checks=by(data('P2_checks'),'key','source','rep','plan')
 for g in ['speed32','speed8']:
  values=[r for r in raw if r['group']==g and r['common']=='True']
  for _,rows in by(values,'key','source','plan').items():
   assert len(set((x['prefix'],x['state'])for x in rows))==1
   for _,d in by(rows,'m').items():assert len(d)==2 and all(d[0][j]==d[1][j]for j in ['k','n','out_sha','cand_sha'])
  assert len(by(values,'key','source','plan'))==p0[g]['starts']
  for stage,records in [('fork',values),('generation',[x for x in nat if x['group']==g])]:
   def make(m):
    a={k:np.array([[float(x['n']),float(x['t'])]for x in v])for (k,),v in by([x for x in records if x['m']==m],'key').items()}
    return {k: v.mean(0) if stage=='fork' else v.sum(0) for k,v in a.items()}
   z=match(make(A),make(S))
   if stage=='generation':assert abs(z['change']-p0[g]['all']['change'])<1e-9
   add('historical',group=g,stage=stage,**z)
  sums=collections.defaultdict(list)
  for k,r in checks.items():
   if r[0]['group']!=g:continue
   if not all(x['terminal']=='False' and all(x[c]=='True'for c in ['cand_across','out_across','common_L','same_candidate','same_out'])for x in r):continue
   vals={x['m']:x for x in table[k]};a=int(vals[A]['k']);s=int(vals[S]['k'])
   for name,v in [('A',a),('S',s),('S+1',min(s+1,15))]:
    x=vals['fixed'+str(v)];sums[name].append([float(x['n']),float(x['t'])])
  assert all(abs(speed(np.sum(v,axis=0))-p0[g]['lookup'][m])<1e-9 for m,v in sums.items())
historic()

for name,rows in D.items():save(name,rows)
print({k:len(v) for k,v in D.items() if v})
