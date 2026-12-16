"""Independent perturbation tests for frozen stops, causal probes and the terminal action."""
from panel import *
import frozen as v
def run():
 rec=readvec()
 log=[]
 for g in glist:
  for f in range(4):
   bit=15^one(f);r=stop(g,bit);idx=r['index'];m=r['actionk'];heads=read(D/f'{g}-{f}-logit.json');spec=books[g,f]
   fmt='F1' if g=='speed8' else 'F12'
   x0=np.where(J[None,:,None]<=m[:,None,None],X[idx],np.nan)
   c=0
   for j in range(1,15):
    ok=m>=j;v0=v.features(v.tensor(x0[:,:j]),None,fmt,None)
    p=v.survival(v.apply(v.bind(heads[str(j)],'cpu'),v0),'logit')
    assert np.allclose(p.numpy()[ok],B['P'][idx[ok],j-1],atol=2e-6,rtol=0)
    assert np.array_equal(v.policy(p[ok],j,spec,v.entry(spec,j)).numpy(),r['act'][ok,j])
    c+=ok.sum()
   for rep in range(3):
    name=U/'fit'/f'{g}-{f}-{rep}';res=load(str(name)+'.npz')
    with open(str(name)+'.pkl','rb') as fd:models=pickle.load(fd)
    with open(U/'fit'/f'{g}-{f}-0-projectors.pkl','rb') as fd:pc=pickle.load(fd)
    q=build(g,r,bit,fitclock(rep),valclock(rep));i=q['i']
    zs=view(r,m<15)
    feat=inputs(x0[m<15],q['m'],ctx[i],zs,q['feat'][3][:,-18:-3],q['dt'],A['hist'][i])
    assert np.array_equal(feat[2],q['feat'][2])
    h=res['i'];w=np.searchsorted(i,h)
    assert np.array_equal(i[w],h) and (cv[h]==f).all()
    new=infer(dict(feat=feat,m=q['m']),models['base'][f])
    assert np.allclose(new[w],res['pred'],atol=1e-8,rtol=0)
    slots=rec['pos'][h];z=rec['v'][slots].copy();mh=res['m'];future=J[None,:]>mh[:,None]
    z[:,1:16][future]=np.nan;z[:,16:][future]=np.nan
    d=proj(z[np.arange(len(h)),mh],pc['d'])[:,:16];t0=proj(z[:,0],pc['t'])[:,:16]
    b=res['H2'];assert np.array_equal(b[:,:38],feat[2][w])
    top=0
    for k,x in dict(H2=b,H3=np.c_[b,d],H4=np.c_[b,t0],H5=np.c_[b,d,t0]).items():
     par=models['models'][k];zz=np.c_[std(x,par['sc']),np.ones(len(h))]
     y=np.c_[expit(zz@par['cl']),zz@par['rg']]
     err=abs(y-res['out_'+k]);assert np.isfinite(y).all() and err.max()<1e-4,err.max()
     top=max(err.max(),top)
     if k=='H5':
      assert np.array_equal(y[:,1]>=res['th'][:,2],res['out_H5'][:,1]>=res['th'][:,2])
      assert np.array_equal(choose(y[:,-3:],res['legal']),choose(res['out_H5'][:,-3:],res['legal']))
    log.append(dict(group=g,rep=rep,fold=f,v3_decisions=c,eligible=len(h),masked_steps=future.sum(),max_recalc_error=top,gate_changes=0,action_changes=0,train_mask=bit))
 write(O/'guard.csv',log)
if __name__=='__main__':run()
