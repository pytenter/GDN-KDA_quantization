"""Small CPU checks, never counted as model runs."""
import numpy as np,csv,sys,os,hashlib,json
from pathlib import Path
def reference(h,v,k,q,g,b):
 y=[]
 for q0,k0,v0,g0,b0 in zip(q,k,v,g,b):
  h=h*np.exp(g0[:,None]);u=(v0-k0@h)*b0
  h=h+k0[:,None]*u;y.append(q0@h)
 return h,np.array(y)
def main(w):
 plan=list(csv.DictReader(open(w/'frozen/online.csv')))
 assert len(plan)==1152 and len(set(r['job_id'] for r in plan))==1152
 for a,b in zip(plan[:576],plan[576:][::-1]):assert (a['method'],a['key'])==(b['method'],b['key'])
 assert len({x['key'] for x in plan})==32
 rng=np.random.default_rng(20261218);count=0
 for width in range(2,17):
  assert 2*width<=32
  h=rng.normal(size=(13,17)).astype('f')
  v,k,q,g,b=(rng.normal(size=s).astype('f') for s in ((width,17),(width,13),(width,13),(width,13),(width,1)))
  k/=np.linalg.norm(k,axis=1)[:,None];g=-abs(g);b=1/(1+np.exp(-b))
  full=reference(h,v,k,q,g,b)[1]
  for n in range(1,width+1):
   hc,ys=reference(h,v[:n],k[:n],q[:n],g[:n],b[:n]);np.testing.assert_array_equal(ys,full[:n])
   hh=h.copy()
   for i in range(n):
    hh=hh*np.exp(g[i,:,None]);hh+=np.outer(k[i],b[i]*(v[i]-k[i]@hh))
   np.testing.assert_allclose(hc,hh,rtol=2e-5,atol=2e-6);count+=1
   assert (n-1 if n<width else width-1)>=0
 print(json.dumps(dict(plan=len(plan),widths=15,synthetic_prefixes=count,seed=20261218)))
if __name__=='__main__':main(Path(sys.argv[1]))
