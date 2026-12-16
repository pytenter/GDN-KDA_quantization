from common import *
from functools import lru_cache
@lru_cache(None)
def stop(g,b):return load(R/f'stops-{g}-{b}.npz')
def stopped(g,b,which,panel):
 z=stop(g,b);j=z['index']
 return view(z,masked(which)[j]&(P[j]==panel))
def trainstops(g,b,panel='V3'):
 return cat([stopped(g,b^one(f),one(f),panel) for f in range(4) if b&one(f)])
def stack(g,panel):
 z=cat([stopped(g,15^one(f),one(f),panel) for f in range(4)])
 return view(z,np.argsort(z['index']))
def classes(z):
 m=z['actionk'];return np.where(m==15,3,np.where(m==z['actionstart'],1,2))
def proxy(g,z,fore=True):
 m=z['actionk'];return np.where(classes(z)==2,fees[g][m-z['actionstart']],0) if fore else np.zeros(len(m))
def book(g,b,T):
 ix=masked(b)&V3&(G==g)
 c=T[ix].mean(0);center=ctx[ix].mean();x=(ctx[ix]-center)/1e4
 slope=x@T[ix]/(x@x+5.)
 rho=(n[ix].sum(0)/T[ix].sum(0)).max()
 return c,center,slope,rho
def old_rows(g,z):
 ix=z['index'];M=z['actionk'];N=len(ix);empty=np.zeros(N)
 a={k:(z[name+'k'],z[name+'cost'],z[name+'calls']) for k,name in zip(['V3','forced','noearly','static'],['action','forced','early','static'])}
 for j in range(1,16):a[f'Fixed-{j}']=(np.full(N,j),empty,empty)
 a['First-error']=(np.minimum(15,L[ix]+1),empty,empty)
 # The action array also covers unvisited depths. Price only the reached path.
 seg=[]
 for r in z['act']:
  j=1;cost=0
  while True:
   w=r[j];cost+=splits[g][j,w if w>0 else j-w]
   if w>0:break
   j-=w
  seg.append(cost)
 a['V3-zero']=(M,np.array(seg),empty)
 for k in ('v2','svip-opt','dloop-full','B3','B4','B5','B6','A3','A9'):
  v=old[k][ix];d=v[:,0].astype(int);a[k]=(d,v[:,1]-(pick(t[ix],d) if v.shape[1]==4 else 0),v[:,2])
 a['Oracle']=(oracle(n[ix],t[ix],np.ones_like(n[ix],bool))+1,empty,empty)
 return a
def stats(k,y,sec,l,m,calls):
 def frac(d):return 100*np.mean(k[l>=d]>=d) if (l>=d).any() else None
 return dict(tps=rate(y,sec),N=int(y.sum()),seconds=sec.sum(),k=k.mean(),commit=y.mean(),ms=sec.mean()*1000,checks=calls.mean() if (calls>=0).all() else None,early_pct=100*(k<l).mean(),over_pct=100*(k>l).mean(),miss=np.maximum(l-k,0).mean(),miss_total=np.maximum(l-k,0).sum(),after_error=np.maximum(k-l-1,0).mean(),waste=np.maximum(k-l,0).mean(),keep8=frac(8),keep12=frac(12),keep15=frac(15))
scopes={'S1':[1],'S2':[2],'both':[1,2]}
def init():
 audit=[];stops=[];orows=[];events=[];freq=[];cl=[];gain=[];check=[];longdiag=[]
 for panel in ['V3','V4']:
  for g in glist:
   z=stack(g,panel);ix=z['index'];l=L[ix];m=z['actionk'];start=z['actionstart'];s=classes(z);orig=z['actioncost'];n0=n[ix];t0=t[ix];N=len(ix);rr=np.arange(N);Y=pick(n0,m);sec=pick(t0,m)+orig
   meta=dict(panel=panel,group=g);bs=old_rows(g,z);rates={}
   assert np.all(1+np.minimum(l[:,None],np.arange(1,16))==n0)
   for rule,(k,fee,j) in bs.items():
    a=stats(k,pick(n0,k),pick(t0,k)+fee,l,m,j);rates[rule]=a['tps']
    ref=next((r['tok_s'] for r in lines(D/'P0.csv') if r['panel']==panel and r['group']==g and r['method']==rule),None)
    if rule[0]=='B' or rule=='A3':ref=next(r['tok_s'] for r in lines(D/('table4.csv' if rule[0]=='B' else 'table1.csv')) if r['panel']==panel and r['group']==g and r['method']==rule)
    if ref is not None:assert abs(a['tps']-float(ref))<1e-5,(meta,rule,a['tps'],ref)
    audit.append(dict(**meta,method=rule,ref=ref,**a))
   assert np.array_equal(bs['Oracle'][0],bs['A9'][0])
   for method,label in zip(['V3','forced','noearly'],['B0','B1','B2']):
    k,c,j=bs[method];p=old[label][ix]
    assert (k==p[:,0]).all() and (j==p[:,2]).all() and np.allclose(p[:,1],pick(t0,k)+c,atol=1e-10,rtol=0)
   if panel=='V3':
    assert ((m<l).sum(),np.maximum(0,l-m).sum())==((306,1081) if g=='speed8' else (323,1159))
   for r in (1,2,3):
    q=s==r;freq.append(dict(**meta,stage=r,count=q.sum(),prompts=len(set(K[ix][q])),short=(q&(l>m)).sum(),equal=(q&(l==m)).sum(),over=(q&(l<m)).sum(),miss=np.maximum(l[q]-m[q],0).sum(),lost8=np.maximum(l[q&(l>=8)]-m[q&(l>=8)],0).sum(),regret=sum((pick(n0,bs['Oracle'][0])-Y+np.array([books[g,f]['rho'] for f in cv[ix]])*(sec-pick(t0,bs['Oracle'][0])))[q])))
   p=z['p'].astype(float);rho=np.array([books[g,f]['rho'] for f in cv[ix]]);cost=np.array([books[g,f]['cost'] for f in cv[ix]]);delta=splits[g][m,1:]
   assert (np.diff(p,axis=1)<=0).all() and p.min()>=0 and p.max()<=1
   def diff(a):return a-pick(a,m)[:,None]
   predN=diff(p.cumsum(1));predC=diff(cost)+delta;actualC=diff(t0)+delta
   pred=predN-rho[:,None]*predC;actual=diff(n0)-rho[:,None]*actualC
   valid=np.arange(1,16)>m[:,None]
   value=pred[(s[:,None]==1)&valid]
   assert value.max()<1e-5 and (z['best'][s==1]==m[s==1]).all()
   check.append(dict(**meta,S1_comparisons=len(value),max_gain=value.max(),violations=(value>1e-5).sum(),nonmonotone=(np.diff(p,axis=1)>0).sum()))
   for j,h in enumerate(ix):
    stops.append(dict(**meta,id=h,prompt=A['prompt_id'][h],prefix=A['prefix'][h],fold=cv[h],ctx=ctx[h],task=A['task'][h],archive_length=A['length'][h],start=start[j],m=m[j],stage=s[j],L=l[j],N=Y[j],seconds=sec[j],cost=orig[j],checks=z['actioncalls'][j],rho=rho[j],path=' '.join(map(str,z['act'][j]))))
   for d in (0,1,2,4,8):
    good=(m+d<=15)&(m<15);end=(m+d).clip(max=15)-1
    prob=p[rr,end] if d else 1-p[rr,end];out=(l>=m+d) if d else (l<m)
    for j in rr[good]:
     events.append(dict(**meta,id=ix[j],d=d,m=m[j],stage=s[j],prob=prob[j],observed=int(out[j]),predN=predN[j,end[j]],trueN=n0[j,end[j]]-Y[j],predT=predC[j,end[j]],trueT=actualC[j,end[j]],predGain=pred[j,end[j]],trueGain=actual[j,end[j]]))
    for loc in [1,2,0]:
     q=good&((s==loc) if loc else True);tag=dict(**meta,stage=loc,d=d)
     if not q.any():continue
     bn=np.minimum((prob*10).astype(int),9);prm=0
     for bi in range(10):
      v=q&(bn==bi)
      if v.any():prm+=abs((prob[v]-out[v]).sum())
     for bi in [-1]+list(range(10)):
      v=q if bi<0 else q&(bn==bi);num=v.sum();u=len(set(K[ix][v]));row=dict(**tag,bin=bi,n=num,prompts=u,unstable=int(u<8 or num<30))
      if num:
       a=prob[v];b=out[v];e=a.clip(1e-9,1-1e-9)
       row.update(pred=a.mean(),obs=b.mean(),bias=(a-b).mean(),gap=abs((a-b).mean()),ece=prm/q.sum(),ece_part=abs((a-b).sum())/q.sum(),brier=np.mean((a-b)**2),nll=-np.where(b,np.log(e),np.log1p(-e)).mean())
      cl.append(row)
     if not d:continue
     for name,sub in [('all',q),('long8',l>=8),('0',l==0),('1-2',(l>0)&(l<3)),('3-4',(l>=3)&(l<5)),('5-7',(l>=5)&(l<8)),('8-11',(l>=8)&(l<12)),('12-14',(l>=12)&(l<15)),('15+',l==15)]:
      v=q&sub
      if not v.any():continue
      keys=(rr[v],end[v]);a=predN[keys];b=diff(n0)[keys];u=pred[keys];w=actual[keys]
      gain.append(dict(**tag,bin=name,n=v.sum(),prompts=len(set(K[ix][v])),predN=a.mean(),trueN=b.mean(),bias=(a-b).mean(),mae=np.abs(a-b).mean(),predG=u.mean(),trueG=w.mean(),gain_mae=np.abs(u-w).mean(),sign=((u>0)==(w>0)).mean(),fn=np.mean(u[w>0]<=0) if (w>0).any() else None,fp=np.mean(u[w<0]>0) if (w<0).any() else None,loss=np.sum(np.maximum(w,0)-w*(u>0))))
   choices=[(0,),(0,1),(0,2),(0,4),(0,1,2),(0,1,2,4),(0,1,2,4,8),tuple(range(15))]
   for rep in ([3,0,1,2] if panel=='V3' else [3]):
    tr=fitclock(rep)[ix];ev=valclock(rep)[ix];v3=rate(Y,pick(ev,m)+orig)
    ks=oracle(n0,tr,np.ones_like(n0,bool))+1;ref_oracle=rate(pick(n0,ks),pick(ev,ks))
    for sc,st in scopes.items():
     use=np.isin(s,st);dk=np.arange(1,16)[None,:]-m[:,None]
     for o,options in enumerate(choices):
      ok=(dk==0)|(np.isin(dk,options)&use[:,None]);eligible=ok.sum(1)>1
      for bill in ('raw','ledger','charged'):
       add={'raw':0,'ledger':orig[:,None],'charged':orig[:,None]+np.where(ok,delta,0)+((proxy(g,z)+fees[g][1])*eligible)[:,None]}[bill]
       k=oracle(n0,tr+add,ok)+1
       y=pick(n0,k);time=pick(ev+add,k);speed=rate(y,time)
       orows.append(dict(**meta,rep=rep,scope=sc,method='O'+str(o),pricing=bill,tps=speed,vsV3=(speed/v3-1)*100,vsNoearly=(speed/rate(pick(n0,bs['noearly'][0]),pick(ev,bs['noearly'][0])+bs['noearly'][1])-1)*100,vsStatic=(speed/rate(pick(n0,bs['static'][0]),pick(ev,bs['static'][0])+bs['static'][1])-1)*100,gap_closed=100*(speed-v3)/(ref_oracle-v3),eligible=eligible.mean(),extended=(k>m).mean(),d=(k-m).mean(),extraN=(y-Y).mean(),extra_ms=np.mean(time-pick(ev,m)-orig)*1e3,tokens=y.sum(),seconds=time.sum()))
       if bill=='charged':np.savez_compressed(R/f'oracle-{panel}-{g}-{rep}-{sc}-{o}.npz',id=ix,k=k,y=y,sec=time)
    for num,name in [(8,'A3'),(9,'Oracle')]:
     k=bs[name][0] if num==8 else oracle(n0,tr,np.ones_like(n0,bool))+1
     cost=orig if num==8 else 0;secs=pick(ev,k)+cost;y=pick(n0,k);speed=rate(y,secs)
     orows.append(dict(**meta,rep=rep,scope='both',method='O'+str(num),pricing='reference',tps=speed,vsV3=(speed/v3-1)*100,vsNoearly=(speed/rate(pick(n0,bs['noearly'][0]),pick(ev,bs['noearly'][0])+bs['noearly'][1])-1)*100,vsStatic=(speed/rate(pick(n0,bs['static'][0]),pick(ev,bs['static'][0])+bs['static'][1])-1)*100,gap_closed=(speed-v3)/(ref_oracle-v3)*100,eligible=(m<15).mean() if num==8 else 1.,extended=(k>m).mean(),d=(k-m).mean(),extraN=(y-Y).mean(),extra_ms=np.mean(secs-pick(ev,m)-orig)*1e3,tokens=y.sum(),seconds=secs.sum()))
   print(meta,check[-1],freq[-3:],flush=True)
 for name,a in [('P0',audit),('stages',freq),('table1',orows),('table2A',cl),('table2B',gain),('S1_check',check),('stops',stops)]:write(O/(name+'.csv'),a)
 write(R/'calibration-events.csv.gz',events)
if __name__=='__main__':init()
