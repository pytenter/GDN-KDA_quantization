"""CPU tiled reference for the candidate partition, prefix pointer, tail and masked rows."""
import numpy as np,math,json
from snapshot import output_limit
from split_plan import make_anchors
def run():
 rng=np.random.default_rng(20261218); mx=0;count=0;empty=0
 for n in (0,1,30,31,32,33,63,64,65,127,255,511,1021,1024,1025,2053):
  for w in (2,3,4,5,6,8,12,16):
   pages=rng.permutation(n+w+11)[:n+w];K=rng.normal(size=(n+w+11,24)).astype('f')
   Q=rng.normal(size=(w,24)).astype('f')
   a=Q@K[pages].T/np.float32(5)
   a[np.arange(n+w)[None,:]>n+np.arange(w)[:,None]]=-np.inf
   z=np.logaddexp.reduce(a.astype(float),axis=1);v=np.exp(a-z[:,None])@K[pages,:16]
   for S in (8,16,32):
    ma=np.full((w,S),-1e30,'f');out=np.zeros((w,S,16),'f');den=np.zeros_like(ma);seen=np.zeros(n+w,int)
    for s in range(S):
     for t in range(s*32,n+w,32*S):
      js=np.arange(t,min(t+32,n+w))
      j=np.array([pages[l] if l<n else pages[n:][l-n] for l in js])
      seen[js]+=1
      y=Q@K[j].T/np.float32(5);y[js[None,:]>n+np.arange(w)[:,None]]=-np.inf
      top=np.maximum(ma[:,s],y.max(1));fac=np.exp(ma[:,s]-top);prob=np.exp(y-top[:,None])
      out[:,s]=out[:,s]*fac[:,None]+prob@K[j,:16]
      den[:,s]=den[:,s]*fac+prob.sum(1);ma[:,s]=top
    empty+=int((den==0).sum())
    lse=ma+np.log(den.clip(1e-20));res=np.logaddexp.reduce(lse,axis=1)
    ans=(out/den.clip(1e-20)[:,:,None]*np.exp(lse-res[:,None])[:,:,None]).sum(1)
    e=max(abs(v-ans).max(),abs(z-res).max());mx=max(mx,e)
    assert e<1e-5 and (seen==1).all();count+=1
 assert output_limit([1,156895,2],3,{156895})==([1,156895],'eos')
 assert output_limit([1,2,156895],2,{156895})==([1,2],'length')
 assert sum(i is None for i in make_anchors([1]).values())==7
 print(json.dumps(dict(count=count,empty_head_rows=empty,reference_max=float(mx),clip_eos=True)))
if __name__=='__main__':run()
