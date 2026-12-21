"""Private calibration checks. Only aggregate reliability statistics are released."""
from train43 import *
from scipy.stats import rankdata
def diagnostics():
 models=read(Z/'models.json')
 pred=np.zeros((len(a),14,15),'f');cor=pred.copy()
 reach={s:np.zeros((len(a),14),bool) for s in ['C3',*ARMS]}
 dist=[];abl=[];caps=[]
 for i,r in enumerate(a):
  f=str(r['fold']);b=r['band'];z=models[f]
  assert z['test']==names({int(f)}) and z['train']==names(full-{int(f)}) and z['base']==sig(base[f]['heads'])
  assert r['key'] in z['test'] and set(z['test']).isdisjoint(z['train']+external)
  for m in range(1,15):
   p=predict(X[i],base[f]['heads'],m)
   pred[i,m-1]=p;cor[i,m-1]=calibrated(p,*np.asarray(z['cal'][b][m-1],'f'))
  for arm in ['C3',*ARMS]:
   k,seq=actions(X[i],base[f],b) if arm=='C3' else route(X[i],base[f],z,b,arm)
   reach[arm][i,[x[0]-1 for x in seq]]=True
   dist.append((b,f,arm,k,seq))
   if arm=='C3':continue
   for variant,raw,mask in [('cal',False,None),('uncalibrated',True,None)]+([('only1',False,'B'),('only2',False,'C')] if arm=='D' else []):
    dep,ac=route(X[i],base[f],z,b,arm,raw,mask)
    fees=z['prices'][b]['fees']
    abl.append(dict(band=b,fold=f,key=r['key'],anchor=r['anchor'],method=arm,variant=variant,k=dep,N=int(N[i,dep-1]),
        fee=fees[0]+sum(fees[x[3]] for x in ac if x[2]=='CHECK'),judgments=len(ac),b1=sum(x[2:] == ['CHECK',1] for x in ac),b2=sum(x[2:]==['CHECK',2] for x in ac)))
 for b in BANDS:
  for foldid,z in models.items():
   mask=(bands==b)&(fold==int(foldid))
   for arm in ['C3',*ARMS]:
    d=[(k,seq) for t,f,n,k,seq in dist if (t,f,n)==(b,foldid,arm)]
    for m in range(1,15):
     raw=pred if arm=='C3' else cor
     charge=np.array((base[foldid]['cost'] if arm=='C3' else z['prices'])[b]['charge'])
     lock=m+(1+raw[mask,m-1].cumsum(1)-charge)[:,m-1:].argmax(1)
     seen=[x for k,s in d for x in s if x[0]==m]
     caps.append(dict(band=b,fold=foldid,method=arm,m=m,n=len(d),reached=len(seen),best_all=','.join(map(str,sorted(set(lock)))),
       lock_actual=','.join(map(str,sorted({x[1] for x in seen}))),chosen=','.join(map(str,sorted({k for k,s in d}))),
       lock4_n=sum(x[1]>=4 for x in seen),stop_here=sum(x[0]==m and x[2]=='LOCK' for x in seen)))
 table(P/'T2_reach.csv',caps)
 scores=[]
 for b in BANDS:
  for f0 in [-1,0,1,2,3]:
   mask=(bands==b)&((fold==f0) if f0!=-1 else True)
   for u in range(14):
    for part,flt in [('all',mask),('C3_at_2',mask&reach['C3'][:,1])]+[(name,mask&sel[:,u]) for name,sel in reach.items()]:
     n=int(flt.sum())
     for j in range(15):
      y=ys[flt,j];pos=int(y.sum())
      r=dict(band=b,fold=f0,m=u+1,j=j+1,population=part,n=n,positive=pos,rate=pos/n if n else None)
      for label,mat in [('raw',pred),('cal',cor)]:
       v=mat[flt,u,j].astype(float)
       r[label+'_mean']=float(v.mean()) if n else None
       r[label+'_Brier']=float(np.mean((v-y)**2)) if n else None
       r[label+'_AUROC']=float((rankdata(v)[y==1].sum()-pos*(pos+1)/2)/(pos*(n-pos))) if 0<pos<n else None
      scores.append(r)
 table(P/'T2_all.csv',scores)
 table(P/'T2.csv',[r for r in scores if r['fold']==-1 and r['m']<=3 and r['j'] in (3,4,5)])
 assert [r['positive'] for r in scores if (r['band'],r['m'],r['j'],r['population'],r['fold'])==('32K',2,4,'C3_at_2',-1)]==[49]
 T,logs=costs();ix={(x['key'],x['anchor']):i for i,x in enumerate(a)}
 for r in abl:r['segment_ns']=round(float(T[ix[r['key'],r['anchor']],r['k']-1])*1e9)
 table(P/'cpu_ablation.csv',abl)
 agg=[]
 for b,x,v in sorted(set((r['band'],r['method'],r['variant']) for r in abl)):
  rows1=[r for r in abl if (r['band'],r['method'],r['variant'])==(b,x,v)]
  tot=lambda field:sum(r[field] for r in rows1)
  secs=tot('segment_ns')*1e-9
  agg.append(dict(band=b,method=x,variant=v,n=len(rows1),N=tot('N'),k=tot('k')/len(rows1),judgments=tot('judgments'),b1=tot('b1'),b2=tot('b2'),segment_only_est=tot('N')/secs,including_est_fee=tot('N')/(secs+tot('fee'))))
 table(P/'T5_cpu.csv',agg)
 pr=[];ledger=[]
 for S in masks(3):
  f,=full-S
  for b in BANDS:
   z=price(S,T,logs)[b];assert z==models[str(f)]['prices'][b]
   for k,sec in enumerate(z['seconds'],1):
    pr.append(dict(fold=f,band=b,k=k,n=z['n'],rho=z['rho'],best=z['best'],ms=1000*sec,delta_ms=1000*(sec-z['seconds'][k-2]) if k>1 else None,charge=z['charge'][k-1],first_us=z['fees'][0]*1e6,b1_us=z['fees'][1]*1e6,b2_us=z['fees'][2]*1e6,clipped=sum(v<0 for v in z['signed'])))
  sets=read(Z/'all.json')
  value={}
  for i,arm,m,k,op,arg,ul,v,y,prediction in read(Z/f'ledger{f}.json'):
   group1=int(fold[i]);assert group1!=f
   pars=sets[group(S-{group1})]['prices'][bands[i]]
   assert abs(ul-(N[i,k-1]-pars['rho']*T[i,k-1]))<1e-10
   legal=[b for b in STEPS[arm] if b+m<15]
   for b in legal:
    nextv=value[i,arm,m+b]-pars['rho']*(pars['fees'][b] if arm!='D0' else 0)
    assert abs(y[b-1]-nextv+ul)<1e-9
   pick=max(legal,key=lambda b:(prediction[b-1],-b)) if legal else 0
   if pick and prediction[pick-1]>0:
    assert op=='CHECK' and arg==pick and abs(v-(ul+y[pick-1]))<1e-9
   else:assert op=='LOCK' and arg==k and v==ul
   value[i,arm,m]=v
  ledger.append(dict(fold=f,rows=len(value),expected=int((fold!=f).sum())*14*4))
  assert ledger[-1]['rows']==ledger[-1]['expected']
 table(P/'T3.csv',pr);table(P/'ledger.csv',ledger)
 paired=[]
 for block in ('price','snapshot'):
  sums=defaultdict(list)
  for r in rows(P/(block+'_fee_ns.csv')):
   assert int(r['on'])-int(r['off'])==int(r['delta'])
   sums[(r['band'],r['key'],int(r['m']),int(r['b']))].append(int(r['delta']))
  assert len(sums)==31*26 and all(len(v)==3 for v in sums.values())
  for b,x,y in sorted({(p,r,s) for p,q,r,s in sums}):
   arr=np.array([st.median(v) for (p,q,r,s),v in sums.items() if (p,r,s)==(b,x,y)])*1e-3
   paired.append(dict(block=block,band=b,m=x,b=y,n=len(arr),median_us=np.median(arr),q25_us=np.percentile(arr,25),q75_us=np.percentile(arr,75),negative=int((arr<0).sum())))
 table(P/'T3_judgment.csv',paired)

