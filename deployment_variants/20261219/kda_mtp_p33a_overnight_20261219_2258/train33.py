"""CPU only. One output bank per held-out fold and policy, using pre-decision tensors only."""
from shared import write,save
import ledger as a,torch,numpy as np,hashlib,sys,os,time,json
from pathlib import Path
from runner import read,put,rows,h
from scipy.optimize import minimize
from scipy.special import expit
from inference33 import design,packed,packet,pred
from joint_check import evaluate
from prior33 import auc
os.environ['CUDA_VISIBLE_DEVICES']=''
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
out=Path('results')
meta={x['key']:x for x in rows(out/'inputs.csv') if x['group']=='speed32'}
bank=read('frozen/short.json')
anchors=read(out/'prior_anchors.json')
def h0(key,p1,p2):
 # Fixed-P3 capture logs p1,p2. Its unused prediction scratch is deliberately ignored.
 m=bank[meta[key]['fold']]['models']['F1_2']
 v=torch.tensor([p1,p2],dtype=torch.float32)
 x=torch.stack([v[1],v[0],v.log().sum(),v.min(),v.sum()*.5])
 return float((((x-torch.tensor(m['mean']))/torch.tensor(m['scale'])).clamp(-12,12).dot(torch.tensor(m['coef']))+m['bias']).sigmoid())
def read_data():
 from collections import Counter
 features=[];labels=[];xx=[];checks=[]
 for key in sorted(meta):
  name='capture-'+key
  assert a.sealed('capture',name,True)
  doc=a.load('capture',name);r=doc['trace']['rounds'];V=torch.load(a.at('capture',name)/(key+'.pt'),weights_only=True,map_location='cpu')
  assert V.shape==(len(r),2,1536) and V.dtype==torch.bfloat16 and torch.isfinite(V).all()
  for i,t in enumerate(r):
   f=t['hidden'];p1=f['p1'];p2=f['p2'];of=h0(key,p1,p2);prefix=t['prefix_sha']
   ident=dict(key=key,fold=meta[key]['fold'],before=t['before'],prefix_sha=prefix)
   assert all(h(V[i,j].view(torch.uint8).numpy().tobytes())==f[tg+'_hash'] for j,tg in enumerate('TM'))
   ref,q=evaluate(bank,key,meta,2,[p1,p2])
   assert abs(ref-of)<5e-5 and int(ref>q)==int(of>q)
   features.append(dict(**ident,idx=i,p1=p1,p2=p2,T_hash=f['T_hash'],M_hash=f['M_hash'],h0=of,source='P3'))
   eligible=i<len(r)-1 and t['N']==1+t['L']
   labels.append(dict(**ident,L=t['L'],N=t['N'],last=int(i==len(r)-1),clipped=int(t['N']!=1+t['L']),eligible=int(eligible),stop=doc['finish']['type'] if i==len(r)-1 else ''))
   if prefix in anchors:
    z=anchors[prefix]
    assert eligible and z['key']==key and z['pos']==t['before'] and z['p']==[p1,p2] and abs(of-z['of'])<5e-5 and (of>q)==z['go'] and z['L']==t['L']
    assert t['N']==z['P3']['n'] and min(t['L'],2)+1==z['P2']['n']
    checks.append(ident)
  xx.append(V.float())
 assert len({r['prefix_sha'] for r in features})==len(features) and len(checks)==124
 write(out/'features.csv',features);write(out/'labels.csv',labels);write(out/'anchor_alignment.csv',checks)
 elig=np.array([bool(r['eligible']) for r in labels])
 v=torch.cat(xx)[elig]
 f=[r for r,b in zip(features,elig) if b];l=np.array([r['L'] for r,b in zip(labels,elig) if b])
 p1,p2=torch.tensor([[x['p1'],x['p2']] for x in f]).T
 C=torch.stack([p2,p1,p1.log()+p2.log(),torch.minimum(p1,p2),(p1+p2)*.5],dim=1)
 put(out/'coverage.json',dict(captured=len(features),eligible=len(f),terminal=sum(r['last'] for r in labels),clipped=sum(r['clipped'] for r in labels),anchors=len(checks)))
 return f,l,C,v[:,0],v[:,1]
def fit(x,y,kind,seed):
 torch.manual_seed(seed)
 d=x.shape[1];assert y.min()==0 and y.max()==1
 mu=x.double().mean(0).float();sd=x.double().std(0,correction=0).float();sd[sd==0]=1
 x=((x-mu)/sd).contiguous()
 z={'mu':mu,'sd':sd}
 if kind=='L':
  X=x.numpy().astype(np.float64);Y=y.numpy().astype(np.float64)
  def fun(theta):
   w,b=theta[:-1],theta[-1];a=X@w+b;p=expit(a)-Y
   return np.logaddexp(0,a*(1-2*Y)).sum()+50*(w@w),np.r_[X.T@p+100*w,p.sum()]
  r=minimize(fun,np.zeros(d+1),method='L-BFGS-B',jac=True,options=dict(maxiter=1000,ftol=1e-11,gtol=1e-5))
  assert r.success,(r.message,r.nit)
  z.update(w=torch.tensor(r.x[:-1],dtype=torch.float32),b=torch.tensor(r.x[-1:],dtype=torch.float32))
  it=r.nit;loss=float(r.fun)
 else:
  net=torch.nn.Sequential(torch.nn.Linear(d,32),torch.nn.ReLU(),torch.nn.Linear(32,1))
  opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
  for it in range(1,13):
   for ii in torch.randperm(len(y)).split(256):
    opt.zero_grad(set_to_none=True);loss=torch.nn.functional.binary_cross_entropy_with_logits(net(x[ii])[:,0],y[ii])
    loss.backward();opt.step()
  loss=float(loss.detach())
  z.update(w=net[0].weight.detach(),b=net[0].bias.detach(),v=net[2].weight.detach()[0],c=net[2].bias.detach())
 assert all(torch.isfinite(v).all() for v in z.values())
 return z,it,loss
def measure(v,X):
 x=(X-v['mu'])/v['sd']
 if 'v' in v:z=(x@v['w'].T+v['b']).relu()@v['v']+v['c']
 else:z=x@v['w']+v['b']
 return z.sigmoid().numpy()
def metrics(m,head,y,p):
 return dict(method=m,metric=head,n=len(y),base=float(y.mean()),auc=auc(y,p),brier=float(np.square(p.astype(np.float64)-y).mean()))
def train():
 f,l,C,T,M=read_data();indices=np.arange(len(f));folds=np.array([x['fold'] for x in f]);y=l>=3;at=l>=2
 heads=Path('frozen/heads');heads.mkdir(exist_ok=True)
 oof={};models=[];mm=[];outputs=[];stat=[];positions=[]
 idx=np.array([i for i,r in enumerate(f) if r['prefix_sha'] in anchors]);assert len(idx)==124
 for m in ['OF1']+[b+'_'+j for b in ('LC','LD','MC','MD') for j in 'C0 H1 H2 H3 H4 H5'.split()]:
  probs={};q=np.array([bank[z]['cost']['32K']['q3'] for z in folds],dtype=np.float32)
  if m=='OF1':prob=np.array([x['h0'] for x in f])
  else:
   X=torch.cat(design(m,C,T,M),1).contiguous()
   for head in packed(m):probs[head]=np.full(len(f),np.nan,dtype=np.float32)
   for fold in '0123':
    te=folds==fold;train=sorted(k for k,r in meta.items() if r['fold']!=fold);test=sorted(set(meta)-set(train))
    assert len(train)==12 and len(test)==4 and all(k in bank[fold]['test'] for k in test)
    path=packet(m,fold);par={};info=[]
    for head in packed(m):
     tr=(~te)&(at if head=='r3' else True);Y=(at if head=='s2' else y)
     seed=int(hashlib.sha256(f'321219|{m}|{fold}|{head}'.encode()).hexdigest()[:8],16)>>1
     t=time.monotonic();v,nit,loss=fit(X[tr],torch.tensor(Y[tr],dtype=torch.float32),m[0],seed);train_sec=time.monotonic()-t
     par.update({head+k:z.numpy() for k,z in v.items()})
     t=time.monotonic();probs[head][te]=measure(v,X[te]);pred_sec=time.monotonic()-t
     info.append(dict(method=m,fold=fold,head=head,seed=seed,train_n=int(tr.sum()),test_n=int(te.sum()),width=X.shape[1],parameters=sum(z.numel() for k,z in v.items() if k not in ('mu','sd')),steps=nit,loss=loss,train_s=train_sec,prediction_s=pred_sec,train_keys='|'.join(train),test_keys='|'.join(test)))
    par.update(train=train,test=test,threshold=q[te][:1],fold=fold)
    if path.exists():
     with np.load(path) as old:assert all(np.array_equal(old[k],v) for k,v in par.items())
    else:
     tmp=path.with_suffix('.tmp')
     with open(tmp,'wb') as g:np.savez(g,**par)
     tmp.rename(path)
    models+=info
    print('HEAD',m,fold,flush=True)
   prob=probs['s2']*probs['r3'] if 's2' in probs else probs['s3']
  assert np.isfinite(prob).all()
  oof[m]=prob;actions=prob>q
  mm.extend([metrics(m,'s3',y,prob),metrics(m,'s3_given2',y[at],prob[at])])
  if 'r3' in probs:mm.extend([metrics(m,'r3',y[at],probs['r3'][at]),metrics(m,'s2',at,probs['s2'])])
  for i,r in enumerate(f):
   outputs.append([m,r['key'],r['before'],r['prefix_sha'],float(prob[i]),int(actions[i]),float(q[i]),*[float(probs[u][i]) if u in probs else None for u in ('s2','r3')]])
  order=sorted(idx,key=lambda i:(-float(prob[i]),f[i]['prefix_sha']))
  top=set(order[:45])
  if m=='OF1':base=top
  hits=sum(int(y[i]) for i in top)
  for i in idx:positions.append(dict(method=m,key=f[i]['key'],prefix_sha=f[i]['prefix_sha'],before=f[i]['before'],hit=int(y[i]),top45=int(i in top),free_action=int(actions[i]),lost=int(y[i] and i in base-top),rescued=int(y[i] and i in top-base)))
  for name,act in [('top45',np.isin(indices,list(top))),('threshold',actions)]+([('oracle',y)] if m=='OF1' else []):
   branches=[anchors[f[i]['prefix_sha']]['P3' if act[i] else 'P2'] for i in idx]
   n=sum(b['n'] for b in branches);ns=sum(b['ns'] for b in branches);rate=1e9*n/ns
   z=read('results/prior.json')['throughput']
   good=int((act[idx]&y[idx]).sum());go=int(act[idx].sum())
   stat.append(dict(method=m,mode=name,go=go,hits=good,false_add=go-good,missed=int(y[idx].sum())-good,rescued=sum(int(y[i]) for i in top-base),lost=sum(int(y[i]) for i in base-top),N=n,ns=ns,free_tps=rate,vsP2=100*(rate/z['P2']-1),vsOF1=100*(rate/z['OF1']-1),vsOF1_free=100*(rate/z['free']-1),budget_P2_us=(1e6*n/z['P2']-ns/1000)/124,budget_OF1_us=(1e6*n/z['OF1']-ns/1000)/124))
 assert len(list(heads.glob('*.npz')))==96
 write(out/'models33.csv',models);write(out/'metrics.csv',mm);write(out/'offline.csv',stat);write(out/'decisions.csv',positions)
 save(out/'oof.jsonl.gz',[['method','key','before','prefix_sha','score','go','q3','s2','r3']]+outputs)
 put('frozen/bank.sha',{str(p):a.digest(p) for p in sorted(heads.glob('*.npz'))})
if __name__=='__main__':train()
