from learn import *
import torch
torch.set_num_threads(1)
# Avoid direct/nested reuse of test-derived OOF rows. Each inner target belongs to a different full base fit.
def price(g,b,T):
 tr=trainstops(g,b)
 i=tr['index'];c,_,_,rho=book(g,b,T);rates=[]
 for name in ['action','early','static']:
  m=tr[name+'k']
  rates.append(rate(pick(n[i],m),pick(T[i],m)+tr[name+'cost']))
 return [rho]+rates
def inner(g,b,T):
 rec=defaultdict(list);loss=defaultdict(float);iso=[]
 def log(tag,h,a,base):
  u,v=objective(a,h);rec[tag].append([base[0]+sum(u),base[1]+sum(v)])
 for val in range(4):
  if not b&one(val):continue
  mask=b^one(val)
  tr=trainstops(g,mask);va=stopped(g,mask,one(val),'V3')
  a=build(g,tr,mask,T,T);q=build(g,va,mask,T,T)
  assert not set(K[a['i']])&set(K[q['i']])
  iso.append([mask,val,len(a['i']),len(q['i'])])
  i=va['index'];base=pick(n[i],va['actionk']).sum(),(pick(T[i],va['actionk'])+va['actioncost']).sum()
  for typ in CAL:
   p=applycal(q['p'],q['stage'],calfit(a,typ))
   e=expected(p,q['m'])-q['rho']*q['dt']
   log(typ,choose(e,q['legal']),q,base);loss[typ]+=np.square(p-q['surv']).sum()
  r=infer(q,fitmodel(a,'M2'))
  for h in np.arange(0,1.01,.1):
   for j in [1,2,3]:log(('risk',round(float(h),2),j),actionrisk(r,h,j,q['legal']),q,base)
  for w in (.1,1.,4.):
   v,_=infer(q,fitmodel(a,'M6',weight=w));log(('joint',w),choose(v,q['legal']),q,base)
  for m0 in ['M4','M5']:
   v=infer(q,fitmodel(a,m0));log(m0,choose(v,q['legal']),q,base)
   dn,dt=objective(q,choose(v,q['legal']))
   for s in (1,2):
    j=q['stage']==s
    rec[('gate',m0,s)].append([dn[j].sum(),(dt[j]+q['proxy'][j]).sum(),j.sum()])
 score={k:sum(t[0] for t in v)/sum(t[1] for t in v) for k,v in rec.items() if k[0]!='gate'}
 best=lambda tag:max([k for k in score if isinstance(k,tuple) and k[0]==tag],key=score.get)
 cal=max(CAL,key=lambda k:(score[k],-loss[k]));a=best('risk');w=best('joint')[1]
 winner=max(['M4','M5'],key=score.get)
 gate={}
 for meth in ('M4','M5'):
  vals=[]
  for s in (1,2):
   dn,dt,size=np.sum(rec['gate',meth,s],axis=0)
   vals.append((dn/price(g,b,T)[1]-dt)*1e6/max(1,size))
  gate[meth]=vals
 return dict(cal=cal,threshold=a[1],depth_index=a[2],weight=w,chosen=winner,gate=gate,scores={str(k):v for k,v in score.items()},inner=iso)
def solve_rho(tr,z,T,g):
 p=expected(tr['p'],tr['m']);rho=tr['rho'];i=z['index'];k=z['actionk']
 y=pick(n[i],k).sum();t0=(pick(T[i],k)+z['actioncost']).sum()+(tr['proxy']+tr['fee']).sum()
 series=[rho]
 for j in range(40):
  act=choose(p-rho*tr['dt'],tr['legal'])
  u,v=objective(tr,act)
  r=(y+u.sum())/(t0+v.sum());series.append(r)
  if abs(r-rho)<1e-9:break
  if any(abs(r-x)<1.e-9 for x in series[:-1]):break
  rho=r
 return series
def experiment(g,rep,f):
 b=15^one(f);T=fitclock(rep);V=valclock(rep)
 z=trainstops(g,b);tr=build(g,z,b,T,T)
 other=trainstops(g,b,'V4');aux=build(g,other,b,T,T)
 sel=inner(g,b,T)
 rates=price(g,b,T);steps=solve_rho(tr,z,T,g);rates.append(steps[-1]);rates.append(rates[0])
 par=dict(selection=sel,rhos=rates,iterates=steps,clock=book(g,b,T),calibrators={u:calfit(tr,u) for u in CAL},models={})
 index=ii[masked(one(f))&(G==g)]
 r=stop(g,b);assert np.array_equal(index,r['index'])
 q=build(g,r,b,T,V)
 assert not set(A['prompt_id'][q['i']])&(set(A['prompt_id'][tr['i']])|set(A['prompt_id'][aux['i']]))
 output={};catalog=[]
 def save(name,gain,category,fore=True,act=None,feat='F2',method='analytic',params=0,auxfee=0,prisk=None,rho=None):
  assert np.isfinite(gain).all()
  a=choose(gain,q['legal']) if act is None else act
  assert np.all(q['m']+np.r_[0,DS][a]<=15)
  output[name]=np.column_stack((a,np.where(q['legal'],gain,0),q['proxy']*fore+auxfee,np.full(len(a),rho or q['rho'])))
  if prisk is not None:par[name+'_risk']=prisk
  catalog.append(dict(group=g,rep=rep,fold=f,method=name,category=category,arch=method,features=feat,dim=q['feat'][int(feat[1])].shape[1] if feat!='p' else 15,params=params,terminal_recompute=int(fore),auxfee=auxfee))
 for typ in CAL:
  p=applycal(q['p'],q['stage'],par['calibrators'][typ]);exp=expected(p,q['m'])
  par['survival_'+typ]=p
  score=exp-rates[0]*q['dt']
  save('cal_'+typ,score,'cal',feat='p')
  if typ=='raw':
   for j,price0 in enumerate(rates):
    save('C'+str(j),exp-price0*q['dt5' if j==5 else 'dt'],'price',feat='p',rho=price0)
   for price0 in pr['rhos']:save(f'rho{price0}',exp-price0*q['dt'],'sweep',feat='p',rho=price0)
   save('M0',score,'core',feat='p')
   par['predN_raw']=exp
  if typ==sel['cal']:
   save('M1',score,'core',feat='p')
   for tag,rh,tt in [('cal_rho',1,'dt'),('cal_time',0,'dt5'),('cal_rho_time',1,'dt5')]:
    save(tag,exp-rates[rh]*q[tt],'cal',feat='p',rho=rates[rh])
   par['predN_m1']=exp
 for name in ['M2','M3','M4','M5','M5offset','M6','M7','M7c']:
  model=fitmodel(tr,name,weight=sel['weight']);par['models'][name]=model
  y=infer(q,model);a=None;prisk=None
  if name=='M2':
   prisk=y;a=actionrisk(y,sel['threshold'],sel['depth_index'],q['legal'])
   y,par['risk_factors']=risk_gain(tr,q,y)
  if name=='M6':y,prisk=y
  save(name,y,'core',act=a,prisk=prisk,params=params(model),method={'M2':'logistic','M3':'logistic','M6':'shared-rank2','M7':'pair','M7c':'weighted-CE'}.get(name,'ridge'))
 # Capacity analysis: evaluate both predeclared targets and a train-only selector.
 for nam in ['M4','M5','M3']:
  for j in range(4):
   tag=nam+'_F'+str(j)
   model=fitmodel(tr,nam,j);par['models'][tag]=model
   save(tag,infer(q,model),'feature',fore=j>=2,feat='F'+str(j),method='logistic' if nam=='M3' else 'ridge',params=params(model))
 for nam in ['M4','M5']:
  for width in [(16,),(32,),(32,32)]:
   desc='MLP'+'x'.join(map(str,width));tag=nam+'_'+desc
   model=fitmodel(tr,nam,2,arch=width);par['models'][tag]=model
   save(tag,infer(q,model),'capacity',params=params(model),method=desc)
 for suffix in ['_F2','_MLP16','_MLP32','_MLP32x32']:
  tag=sel['chosen']+suffix
  save('chosen'+suffix,output[tag][:,1:4],'capacity',params=params(par['models'][tag]),method='inner'+suffix)
 # Auxiliary replay: separate fits with continuous, strictly lagged history, never mixed in V3 training.
 extra=read(D/'history-price.json')
 for j in (3,4,5):
  tag='history_F'+str(j);model=fitmodel(aux,'M5',j);par['models'][tag]=model
  save(tag,infer(q,model),'history',feat='F'+str(j),method='ridge',params=params(model),auxfee=extra[{3:'none',4:'length',5:'full'}[j]]*1e-6)
 par['test_idx']=q['i'];par['train_idx']=tr['i'];par['v4_train_idx']=aux['i']
 dest=R/'models'/f'{g}-{rep}-{f}'
 with dest.with_suffix('.pkl').open('wb') as h:pickle.dump(par,h,protocol=4)
 np.savez_compressed(dest.with_suffix('.npz'),idx=q['i'],predN_raw=par['predN_raw'],predN_m1=par['predN_m1'],legal=q['legal'],dt=q['dt'],dt5=q['dt5'],dn=q['dn'],actual=q['actual'],label=q['label'],**output)
 dump(dest.with_suffix('.json'),dict(selection=sel,rhos=rates,steps=steps,catalog=catalog))
 print(g,rep,f,len(tr['m']),len(q['m']),sel['cal'],sel['chosen'],flush=True)
if __name__=='__main__':
 for g in glist:
  if len(sys.argv)>1 and sys.argv[1]!=g:continue
  for rep in [3,0,1,2]:
   for f in range(4):experiment(g,rep,f)
