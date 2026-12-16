from base import *
import ast,torch,types
from hashlib import sha256
torch.set_num_threads(1)
# Run the saved functions themselves. Ignore unrelated deployment imports.
for file,fn in [('signals','vector'),('utility_models','folds'),('predict3','features tensor bind apply survival'),('decide3','init score design policy'),('interval3','ridge entry estimate take fit')]:
 code=(inp/(file+'.py')).read_text()
 mod=types.ModuleType(file);sys.modules[file]=mod
 for f in ast.parse(code).body:
  if isinstance(f,ast.FunctionDef) and f.name in fn.split():
   exec(ast.get_source_segment(code,f),globals());setattr(mod,f.name,globals()[f.name])
for row in (inp/'SHA256SUMS').read_text().splitlines():
 h,name=row.split('  ');assert sha256((inp/name).read_bytes()).hexdigest()==h
assert np.array_equal(folds(K),F) and len(set(ID))==128 and len(set(zip(ID,ds['prefix'])))==2852
assert (ds['panel']=='V3').all() and np.isfinite(H).all() and (H>0).all() and H.shape==(2852,15,3)
assert np.array_equal(H.mean(2),T) and np.array_equal(Y,np.minimum(L[:,None],z)+1)
assert len(set(zip(K,ID)))==128
out={};rows=[];audit=[];raw={}
ref={(r['group'],r['method']):float(r['tok_s']) for r in csvin(inp/'P0.csv') if r['panel']=='V3'}
req=csvin(inp/'requests.csv');assert len(req)==len(set((r['key'],r['method'],r['repeat']) for r in req))==8064
online=[]
for r in csvin(inp/'performance.csv'):
 a=[e for e in req if e['group']==r['group'] and e['method']==r['method']]
 q=sum(int(e['decode_tokens']) for e in a)/sum(float(e['decode_seconds']) for e in a)
 assert abs(q-float(r['tok_s']))<1e-5 and len(set(e['key'] for e in a))==96
 online.append(dict(group=r['group'],method=r['method'],requests=len(a),rate=q))
csvout(w/'historical_online.csv',online)
for g in GG:
 ix=I(g);assert len(ix)==(1382 if g==g8 else 1470) and len(set(ID[ix]))==64
 def put(method,i,k,cost=0,path=None):
  k=np.broadcast_to(k,(len(i),));r=raw.setdefault(method,np.zeros((N,18)))
  r[i,0]=k;r[i,1]=pick(Y[i],k);r[i,2]=pick(T[i],k)+cost
  if path is not None:r[i,3:]=path
 for j in z:put('Fixed-'+str(j),ix,j)
 put('Oracle',ix,opt(Y[ix],T[ix]))
 for k in ['dloop-full','svip-opt','v2']:put(k,ix,prior[k][ix,0].astype(int),prior[k][ix,1])
 for f in range(4):
  tr=I(g,15^(1<<f));te=I(g,1<<f);assert not set(ID[tr])&set(ID[te])
  sp=spec(g,f);model=sp['model'];p=np.load(inp/f'{g}-o{f}.npz')['p']
  np.testing.assert_allclose(p[te],old['P'][te],atol=1e-5)
  heads=read(inp/f'{g}-{f}-logit.json');err=0
  for m in range(1,15):
   xx=features(tensor(X[te,:m]),tensor(ctx[te]),model.split('-')[1],None)
   pp=survival(apply(bind(heads[str(m)],'cpu'),xx),'logit').numpy()
   err=max(err,abs(pp-p[te,m-1]).max())
  assert err<.0001,err
  price={k:sp[k] for k in ['rho','cost','fee','delta']}
  for kind in ['D1','D2','D3','D4']:
   ctrl=fit(take(ds,p,tr),price,model,kind,[1,2])
   rs=estimate(take(ds,p,te),ctrl)
   match=next(r for r in csvin(inp/f'sweep-{g}-{f}.csv') if r['model']==model and r['kind']==kind and int(r['set'])==2)
   audit.append(dict(group=g,fold=f,train_ids=len(set(ID[tr])),test_ids=len(set(ID[te])),kind=kind,max_pred_error=err,archived=float(match['tok_s']),recompute=float(rs['N'].sum()/rs['sec'].double().sum())))
   put(kind,te,rs['k'].numpy(),rs['fee'].numpy(),rs['path'].numpy())
  for name,mode,step in [('V3','free',1),('forced','one',1),('noearly','noearly',1),('every1','period',1),('every2','period',2),('every3','period',3)]:
   rs=estimate(take(ds,p,te),dict(**sp,restrict=mode,schedule=list(range(1,15,step))))
   put(name,te,rs['k'].numpy(),rs['fee'].numpy(),rs['path'].numpy())
 for method,d in raw.items():
  r=rate(d[ix,1],d[ix,2]);target=ref.get((g,method))
  rows.append(dict(group=g,method=method,prefixes=len(ix),tokens=d[ix,1].sum(),seconds=d[ix,2].sum(),tok_s=r,archived=target,error=r-target if target else None))
 print(g,' '.join(f"{r['method']}={r['tok_s']:.3f}" for r in rows if r['group']==g and not r['method'].startswith('Fixed')))
csvout(w/'01_reproduction.csv',rows);csvout(w/'p0_folds.csv',audit);np.savez_compressed(u/'baseline.npz',**raw)
print('max archive error',max(abs(r['error'] or 0) for r in rows),max(abs(r['archived']-r['recompute']) for r in audit))
