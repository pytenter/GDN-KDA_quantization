from learn import *
from scipy.stats import rankdata
def delta(a,b):return (a/b-1)*100
def pct(a):return 100*a.mean() if a.size else None
def paired(idx):
 keys,inv=np.unique(K[idx],return_inverse=True);N=len(keys);rng=np.random.default_rng(446)
 boot=rng.multinomial(N,np.ones(N)/N,size=10000).astype(float)
 mask=rng.integers(2,size=boot.shape).astype(float)
 def cal(a,b):
  y,t,r,v=[np.bincount(inv,weights=x) for x in (a['y'],a['sec'],b['y'],b['sec'])]
  S=np.column_stack([y,t,r,v]);e=boot@S
  lo,hi=np.quantile(delta(e[:,0]/e[:,1],e[:,2]/e[:,3]),[.025,.975])
  q=delta(y/t,r/v);gain=delta(rate(y,t),rate(r,v));u,w=mask@np.stack([r-y,v-t],1)[:,0],mask@(v-t)
  score=np.abs(np.log((y.sum()+u)/(t.sum()+w)*(v.sum()-w)/(r.sum()-u)))
  pv=(1+(score>=abs(np.log1p(gain/100))-1e-12).sum())/10001
  return dict(prompts=N,wins=int((q>1.e-8).sum()),ties=int((abs(q)<=1.e-8).sum()),median=np.median(q),gain=gain,lo=lo,hi=hi,p=pv)
 return cal
def fromfits(g,panel,rep):
 z=stack(g,panel);ix=z['index'];m=z['actionk'];s=classes(z);N=len(ix);l=L[ix];raw=valclock(rep)[ix];tr=fitclock(rep)[ix]
 design={};catlog={};zero=np.zeros(N);bills=z['actioncost'];T=pick(raw,m)+bills;Y=pick(n[ix],m)
 aux=read(D/'history-price.json')
 for f in range(4):
  name=R/'models'/f'{g}-{rep}-{f}';q=load(name.with_suffix('.npz'));h=read(name.with_suffix('.json'))
  key=q['idx'];valid=P[key]==panel;dst=np.searchsorted(ix,key[valid]);assert np.array_equal(ix[dst],key[valid])
  for v in h['catalog']:
   a=v['method']
   if panel=='V3' and v['category']=='history':continue
   catlog[a]=v
   if a not in design:design[a]=np.zeros((N,6))
   design[a][dst]=q[a][valid]
  for tag in ['M4','M5']:
   if tag+'gate' not in design:design[tag+'gate']=zero.copy()
   design[tag+'gate'][dst]=np.array(h['selection']['gate'][tag])[s[dst]-1]
  for tag in ['predN_raw','predN_m1','dt','dt5']:
   if tag not in design:design[tag]=np.zeros((N,3))
   design[tag][dst]=q[tag][valid]
  if rep==3 or panel=='V3':
   foo=dict(group=g,rep=rep,fold=f,cal=h['selection']['cal'],threshold=h['selection']['threshold'],risk_d=DS[h['selection']['depth_index']-1],jointweight=h['selection']['weight'],selected=h['selection']['chosen'],iterations=len(h['steps'])-1,converged=abs(h['steps'][-1]-h['steps'][-2])<1e-9,**{'C'+str(j):r for j,r in enumerate(h['rhos'])})
   if panel=='V3':folds.append(foo);specs.extend(h['catalog'])
 base=old_rows(g,z);bookR=np.array([book(g,15^one(f),fitclock(rep))[3] for f in range(4)])[cv[ix]]
 end=m[:,None]+DS;legal=end<=15;end=end.clip(max=15)
 dn=n[ix[:,None],end-1]-Y[:,None]
 adjust=splits[g][m[:,None],end]
 dt=raw[np.arange(N)[:,None],end-1]-pick(raw,m)[:,None]+adjust
 truth=dn-bookR[:,None]*dt
 top=np.maximum(0,np.max(np.where(legal,truth,-np.inf),1))
 # Common per-stop truth independent of the predictor. No inference procedure receives it.
 rawz=dict(id=ix,stage=s,m=m,orig_y=Y,orig_sec=T,checks=z['actioncalls'],legal=legal,dn=dn,dt=dt,truth=truth,rho=bookR,top=top,rep=np.full(N,rep))
 for key in ['M4gate','M5gate','predN_raw','predN_m1','dt','dt5']:rawz['f_'+key]=design.pop(key)
 out={}
 def add(name,k,sec,ch,new,fore,scores=0,rho=0):
  gain=np.broadcast_to(scores,(N,3))
  out[name]=dict(k=k,y=pick(n[ix],k),sec=sec,ch=ch,new=new,fore=fore,pred=gain,pricing=np.broadcast_to(rho,(N,)))
 for name in ['V3','forced','noearly','static','v2','dloop-full','svip-opt','B3','B4','B5','B6','A3','Fixed-5','Fixed-6']:
  k,c,j=base[name];add(name,k,pick(raw,k)+c,j,zero,zero)
 k=oracle(n[ix],tr,np.ones_like(n[ix],bool))+1;add('Oracle',k,pick(raw,k),zero,zero,zero)
 for name in design:
  q=design[name];act=q[:,0].astype(int);d=np.r_[0,DS][act]
  assert (d+m<=15).all() and not d[s==3].any()
  # history feedback is accrued per round, independently of whether the terminal probe fires
  hist=catlog[name]['auxfee'];fore=q[:,4]-hist*(s!=3)
  for sc,st in scopes.items():
   active=np.isin(s,st);k=m+active*d
   c=bills+splits[g][m,k]+active*(fees[g][1]+fore)+hist
   add(name if sc=='both' else name+'-'+sc,k,pick(raw,k)+c,z['actioncalls']+active+active*(fore>0),active.astype(float),fore*active+hist,q[:,1:4],q[:,5])
 for sc in scopes:
  a=load(R/f'oracle-{panel}-{g}-{rep}-{sc}-5.npz');assert np.array_equal(ix,a['id'])
  ac=np.isin(s,scopes[sc]);fo=proxy(g,z)*ac
  add('O5' if sc=='both' else 'O5-'+sc,a['k'],a['sec'],z['actioncalls']+ac+ac*(fo>0),ac.astype(float),fo)
 assert not (out['M0']['k'][(s==1)]!=m[s==1]).any() or rep!=3
 return rawz,out,catlog
def calc(panel,g,which,info,results,catalog):
 i=info['id'];m=info['m'];s=info['stage'];l=L[i];T=info['orig_sec'];Y=info['orig_y'];fee=fees[g][1];N=len(i);reps=3 if which=='rotate' else 1
 meta=dict(panel=panel,group=g,clock=which);stat=paired(i)
 rates={a:rate(v['y'],v['sec']) for a,v in results.items()}
 methods=['M0','M1','M2','M3','M4','M5','M5offset','M6','M7','M7c']
 if which in ('rotate','mean'):
  for rule in ['M5','M3','M4','M6','M0','M1','M2','M7','M7c']:
   for s0 in [1,2,0]:
    ok=info['legal'] & ((s[:,None]==s0) if s0 else True)
    for d in range(3):
     use=ok[:,d];a=results[rule]['pred'][use,d];b=info['truth'][use,d]
     def auc(x,y):
      p=y.sum();v=len(x)-p
      return ((rankdata(x)[y].sum()-p*(p+1)/2)/(p*v)) if p*v else None
     scores.append(dict(**meta,method=rule,stage=s0,d=DS[d],n=len(a)//reps,auc=auc(a,b>0),mean_pred=a.mean(),mean_true=b.mean(),mae=np.mean(abs(a-b)),sign_error=((a>0)!=(b>0)).mean()))
 for name,v in results.items():
  k,y,sec,calls=v['k'],v['y'],v['sec'],v['new']
  loc=name[-2:] if name.endswith(('-S1','-S2')) else 'both'
  meth=name[:-3] if loc!='both' else name
  catg=catalog.get(meth,{}).get('category','base')
  h=dict(**meta,method=meth,scope=loc,category=catg,prefixes=N//reps)
  h.update(stats(k,y,sec,l,m,v['ch']))
  h['N']/=reps;h['seconds']/=reps;h['miss_total']/=reps
  extra=k>m;dn=y-Y;dt=sec-T;bad=extra&(dn==0)
  rawcost=sec-fee*calls;zero=rawcost-v['fore']
  h.update(extra_pct=pct(extra),valid_pct=pct(extra&(dn>0)),invalid_pct=pct(bad),wrong_given_extend=pct(bad[extra]),wrong_ms=dt[bad].sum()*1e3/reps,wrong_ms_incremental=(dt[bad]-calls[bad]*fee-v['fore'][bad]).sum()*1e3/reps,net_tokens=dn.sum()/reps,net_ms=dt.sum()*1e3/reps,zero=rate(y,zero),fused=rate(y,rawcost),calls=calls.sum()/reps,avg_extra=(k-m).mean(),probe_us=(sec-zero).mean()*1e6)
  for tag in ['V3','forced','noearly','static','M0','M1','O5','Oracle']:
   h['vs_'+tag]=delta(h['tps'],rates[tag])
   if calls.sum():
    h['budget_'+tag]=1e6*(y.sum()/rates[tag]-rawcost.sum())/calls.sum()
    h['budget_all_'+tag]=1e6*(y.sum()/rates[tag]-zero.sum())/calls.sum()
  if catg=='base' and meth not in ['V3','O5','A3']:
   for x in ['extra_pct','valid_pct','invalid_pct','wrong_given_extend','wrong_ms','wrong_ms_incremental','avg_extra']:h[x]=None
  if catg!='base':
   h['vs_scope_O5']=delta(h['tps'],rates['O5' if loc=='both' else 'O5-'+loc])
   legal=info['legal']&calls.astype(bool)[:,None];truth=info['truth'];pred=v['pred']
   net=dn-info['rho']*(dt-v['fore']-fee*calls)
   best=info['top']*calls
   active=calls>0
   h.update(gain_mae=abs(pred[legal]-truth[legal]).mean(),precision=pct(net[extra]>0),recall=pct((net[best>0]>0)),false_extend_net_pct=pct(net[extra]<=0),miss_positive=(best[~extra]).sum()/reps,regret=(best-net).sum()/reps,regret_per=(best-net).mean(),pair_precision=pct(truth[legal&(pred>0)]>0),pair_recall=pct(pred[legal&(truth>0)]>0),missed_positive_n=((best>0)&~extra).sum()/reps,negative_time_ms=dt[extra&(net<=0)].sum()*1000/reps,benefit_net=net.sum()/reps,dim=catalog[meth]['dim'],params=catalog[meth]['params'],features=catalog[meth]['features'],arch=catalog[meth]['arch'])
   assert abs(net[~active]).max(initial=0)<1e-6
   if loc=='both' and which in ['rotate','mean']:
    for us in pr['prices_us']:
     for mode in (['frozen','reselect'] if meth in ['M4','M5'] else ['frozen']):
      fire=(info['f_'+meth+'gate']>=us)&active if mode=='reselect' else active
      scans.append(dict(**meta,method=meth,mode=mode,us=us,tps=rate(np.where(fire,y,Y),np.where(fire,rawcost+us*1e-6*calls,T)),calls=fire.sum()/reps))
  if loc=='both' and which in ('rotate','mean'):
   refs=['V3']
   if meth in methods:refs+=['M1','noearly','static','forced']
   if meth=='M5':refs+=['M0','M3','M4','M5offset','M6','M7']
   if meth=='M6':refs+=['M5']
   for ref in refs:
    if ref==meth:continue
    main=panel=='V3' and which=='rotate' and meth=='M5' and ref in ['V3','M1','noearly','static']
    ps=dict(**meta,method=meth,reference=ref,primary=int(main),**stat(v,results[ref]))
    tests.append(ps)
    if ref=='V3':h.update({c:ps[c] for c in ('lo','hi','p','wins','ties','prompts','median')})
    if meth in ['M5','M1','M4'] and ref in ['V3','M1','static','noearly']:
     qq=results[ref];lens={k:A['length'][j] for j,k in zip(i,K[i])}
     cutoff=np.quantile(list(lens.values()),.75)
     def record(kind,val,sel):
      q=len(set(K[i][sel]));count=sel.sum()//reps
      influence.append(dict(**meta,method=meth,ref=ref,kind=kind,value=val,n=count,prompts=q,unstable=int(q<8),gain=delta(rate(y[sel],sec[sel]),rate(qq['y'][sel],qq['sec'][sel])) if count else None))
     for k0 in np.unique(K[i]):record('drop_prompt',k0,K[i]!=k0)
     record('drop_long_q75',cutoff,A['length'][i]<cutoff)
     for task in np.unique(A['task'][i]):
      record('drop_task',task,A['task'][i]!=task);record('only_task',task,A['task'][i]==task)
  output.append(h)
def run():
 for panel in ('V3','V4'):
  for g in glist:
   infos=[];outs=[]
   for rep in ([3,0,1,2] if panel=='V3' else [3]):
    info,out,catalog=fromfits(g,panel,rep)
    calc(panel,g,'mean' if rep==3 else 'hold'+str(rep),info,out,catalog)
    if rep!=3:infos.append(info);outs.append(out)
    # Each method is stored in the identical order, one row per stopped prefix.
    np.savez_compressed(R/f'pred-{panel}-{g}-{rep}.npz',**info,**{a+'__'+k:v for a,u in out.items() for k,v in u.items()})
   if panel=='V3':calc(panel,g,'rotate',cat(infos),{a:cat([r[a] for r in outs]) for a in out},catalog)
   print('evaluated',panel,g,flush=True)
 family=sorted([r for r in tests if r['primary']],key=lambda r:r['p']);assert len(family)==8
 adj=0
 for j,r in enumerate(family):
  adj=max(adj,(8-j)*r['p']);r['holm']=min(1.,adj)
 for tag,a in [('all',output),('paired',tests),('folds',folds),('specs',specs),('cost_scan',scans),('influence',influence),('action_scores',scores)]:
  write(O/(tag+'.csv'),a)
 for tag,filters in [('table3',['price','cal','sweep']),('table4',['core']),('table5',['feature','capacity','history']),('table6',['core','price','cal','base'])]:
  write(O/(tag+'.csv'),[a for a in output if a['category'] in filters or a['method']=='V3'])
output=[];tests=[];influence=[];folds=[];specs=[];scans=[];scores=[]
if __name__=='__main__':run()
