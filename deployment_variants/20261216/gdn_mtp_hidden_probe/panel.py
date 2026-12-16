"""Prompt-isolated stops. Each training recommendation hides both the held-out and inner item fold."""
from p0 import *
edges=[.50,.70,.90,.95,.99]
def paper():
 global records
 records=load(U/'indices.npz');ix=records['id']
 pos=np.full(size,-1);pos[ix]=np.arange(len(ix));records['pos']=pos.astype(int)
 return records
def visible(i,m,x,hidden,codes):
 j=np.arange(len(m));c=codes[j,m-1]
 d=hidden[j,m];d0=hidden[j,(m-1).clip(min=1)]
 v=x[j,m-1];s=np.where(J[None,:]<=m[:,None],x[:,:,6],0).sum(1)
 return hidden[:,0],d,d0,hidden[:,1],hidden[j,m+15],c,v,s
def readvec():
 rec=paper();p=I/read(I/'tags.json')['capture']/'vectors'
 raw=np.stack([np.load(p/(A['prefix'][i]+'.npy')) for i in rec['id']])
 positions={s['prefix_sha256']:s['position'] for x in read(I/'cases.json') for s in x['samples']}
 rec['gen']=np.array([positions[A['prefix'][i]] for i in rec['id']])
 rec['v']=(raw.astype(np.uint32)<<16).view('f')
 assert np.isfinite(rec['v']).all()
 return rec
def fold(g,rep,f,rec):
 b=15^one(f);T=fitclock(rep);Y=valclock(rep)
 def part(mask,held):
  train=trainstops(g,mask);a=build(g,train,mask,T,T)
  assert not set(A['prompt_id'][a['i']])&set(A['prompt_id'][masked(one(held))|masked(one(f))])
  z=stopped(g,mask,one(held),'V3')
  z=view(z,(rec['pos'][z['index']]>=0)&(classes(z)<3))
  q=build(g,z,mask,T,Y if held==f else T)
  model=fitmodel(a,'M5');score=infer(q,model)
  i=q['i'];r=rec['pos'][i];m=q['m'];idx=np.arange(len(i));le=q['legal']
  assert np.all(rec['id'][r]==i) and np.all(cv[i]==held)
  recd=np.where(le,score,-np.inf).argmax(1)+1;actual=q['label'];opp=(le&(actual>0)).any(1)
  if f==held:
   h=data(g,rep);u=np.searchsorted(h['id'],i)
   assert np.array_equal(h['id'][u],i) and np.allclose(score[le],h['M5__pred'][u][le]) and np.allclose(actual,h['truth'][u])
  ty=np.column_stack((opp,take(actual,recd)>0,L[i,None]>=m[:,None]+np.array([1,2,4,8]),L[i,None]>=[8,12,15],L[i]<m)).astype(float)
  valid=np.ones_like(ty,dtype=bool);valid[:,2:6]=m[:,None]+np.array([1,2,4,8])<=15;valid[:,6:9]=m[:,None]<np.array([8,12,15])
  u=X[i,m-1];p=q['p'];c=q['feat']
  h0=np.column_stack((c[0],u[:,3]));h1=np.column_stack((c[1],u[:,3],ctx[i]))
  h2=np.column_stack((c[2],u[:,3],ctx[i],(p*(1-p)).sum(1),np.sum(p*(J[None,:]>m[:,None]),1),np.where(le,expected(p,m)-q['rho']*q['dt'],0)))
  return dict(i=i,m=m,stage=q['stage'],start=z['actionstart'],rec=recd,legal=le,valid=valid,y=ty,label=actual,pred=score,dn=q['dn'],dt=q['actual'],rho=np.full(len(i),q['rho']),H0=h0,H1=h1,H2=h2,v3=z['act'],r=r),model
 a=[];models={}
 for j in range(4):
  if j==f:continue
  data0,model=part(b^one(j),j);a.append(data0);models[j]=model
 tr=cat(a);te,model=part(b,f);models[f]=model
 assert not set(K[tr['i']])&set(K[te['i']])
 return cat([tr,te]),len(tr['i']),models
def orth(x,n=32):
 mu=x.mean(0,dtype=np.float64);v=x-mu
 lam,q=np.linalg.eigh(v@v.T)
 w=(v.T@q[:,-n:][:,::-1])/np.sqrt(lam[-n:][::-1].clip(min=1e-7))
 w*=np.sign(w[np.abs(w).argmax(0),np.arange(w.shape[1])])
 return mu.astype('f'),w.astype('f')
def proj(x,s):return (x-s[0])@s[1]
def extras(x):
 return np.column_stack((x.mean(1),x.std(1),np.abs(x).mean(1),x.max(1),x.min(1),np.linalg.norm(x,axis=1)))
def train_proj(x,y,n=16):
 mu=x.mean(0);a=x-mu;Y=y-y.mean(0);basis=[]
 # Krylov subspace of training cross covariance with repeated orthogonalization
 v=a.T@Y
 for _ in range(5):
  if basis:
   b=np.column_stack(basis);v-=b@(b.T@v)
  q,_=np.linalg.qr(v)
  basis.append(q);v=a.T@(a@q)
 return mu,np.column_stack(basis)[:,:n]
def matrices(a,cut,rec,repeat,larger=32):
 i=a['i'];r=a['r'];m=a['m'];j=np.arange(len(i));m0=m-1
 ht,hd,last,first,norm,tok,u,lp=visible(i,m,X[i],rec['v'][r],rec['token'][r])
 assert np.allclose(a['H1'][:,6],lp,atol=2e-5)
 # Generate arbitrary future vectors, candidate features and IDs. A change at j>m must be invisible.
 sl=slice(0,min(60,len(i)));mm=m[sl]
 fut=rec['v'][r[sl]].copy();codes=rec['token'][r[sl]].copy();x=X[i[sl]].copy();bad=J>mm[:,None]
 fut[:,1:16][bad]=321;fut[:,16:][bad]=-372;codes[bad]=256;x[bad]=-21
 for before,after in zip((ht,hd,last,first,norm,tok,u,lp),visible(i[sl],mm,x,fut,codes)):assert np.array_equal(before[sl],after)
 b=a['H2'];join=lambda *v:np.column_stack((b,*v))
 p={} if repeat is None else repeat
 if not p:
  for tag,arr in [('d',hd),('t',ht),('n',norm)]:p[tag]=orth(arr[:cut],larger)
 d=proj(hd,p['d']);t0=proj(ht,p['t']);n0=proj(norm,p['n'])
 D0=d[:,:16];T0=t0[:,:16];C=np.column_stack((D0,T0))
 vec={'H0':a['H0'],'H1':a['H1'],'H2':b,'H3':join(D0),'H4':join(T0),'H5':join(C),'H10':C,'H2past':join(rec['prev'][r]),'H2tok':join(tok,np.eye(16)[tok[:,0]]),'H2pos':join(rec['gen'][r],ctx[i],np.eye(2)[(A['task'][i]=='code_debug').astype(int)])}
 vec['M5panel']=b[:,:38];vec['M5panelHD']=np.column_stack([b[:,:38],C])
 vec['H5tok']=np.column_stack((vec['H2tok'],C));vec['H5past']=join(C,rec['prev'][r])
 cos=lambda x,y:(x*y).sum(1)/np.maximum(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1),1e-8)
 prev=proj(last,p['d'])[:,:16];init=proj(first,p['d'])[:,:16]
 vec['H6']=join(C,D0-prev,D0-init,cos(hd,last),cos(hd,first),np.linalg.norm(hd,axis=1)-np.linalg.norm(last,axis=1))
 mu1,sd1=scale(T0[:cut]);mu2,sd2=scale(D0[:cut]);a1=std(T0,(mu1,sd1));a2=std(D0,(mu2,sd2))
 left,_,right=np.linalg.svd(a1[:cut].T@a2[:cut]);align=left@right
 p['align']=(mu1,sd1,mu2,sd2,align)
 v=a1@align;vec['H7']=join(a2-v,a2*v,cos(a2,v),np.linalg.norm(hd,axis=1),np.linalg.norm(ht,axis=1))
 vec['Hstat']=join(extras(ht),extras(hd));vec['HN']=join(n0[:,:16]);vec['H5_32']=join(d[:,:32],t0[:,:32])
 if larger>32:
  for num in (8,64,128):vec['H5_'+str(num)]=join(d[:,:num],t0[:,:num])
 labels=np.column_stack([a['y'],np.where(a['legal'],a['label'],0)])[:cut]
 p['super']=[train_proj(x[:cut],labels) for x in (hd,ht)]
 vec['Hsup']=join(*[proj(x,s) for x,s in zip((hd,ht),p['super'])])
 bins=np.digitize(u[:,0],edges)
 for seed in [446,917,2026]:
  rng=np.random.default_rng(seed)
  tag='' if seed==446 else '_'+str(seed)
  rs=np.arange(len(i));grp=1000*(j<cut)+10*m+bins
  for gr in np.unique(grp):
   sub=j[grp==gr]
   if len(sub)>1:
    sub=rng.permutation(sub);rs[sub]=np.roll(sub,1)
  vec['H8'+tag]=join(C[rs]);vec['H9'+tag]=join(rng.normal(size=C.shape))
  rt=rng.normal(size=(hd.shape[1],32)).astype('f')/np.sqrt(32.)
  rr=hd@rt;ss=ht@rt
  for dim in (16,32):vec['Hrp'+str(dim)+tag]=join(rr[:,:dim],ss[:,:dim])
  if seed==446:
   vec['Hperm']=join(C[np.r_[rng.permutation(cut),cut+rng.permutation(len(i)-cut)]])
   p['moved']=[int(np.sum(rs[cut:]!=j[cut:])),len(i)-cut]
 return vec,p
