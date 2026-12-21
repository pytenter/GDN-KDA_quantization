"""Historical sparse-anchor proxy, NOT chronological online performance or a GPU run."""
from plan import *
from qs_policy import Feedback
def run(base):
 path=base/'fixed_times.csv'
 assert hashlib.sha256(path.read_bytes()).hexdigest()=='367024059bd09c4d61a3c9e618b51ff8cc208eeae73cc3ba1389fa203e6f8fa1'
 data={}
 for r in readrows(path):
  z=data.setdefault((r['key'],int(r['anchor'])),dict(t=[None]*15,L=int(r['L']),b=r['band'],f=int(r['fold'])))
  k=int(r['k']);assert z['t'][k-1] is None and int(r['N'])==min(z['L'],k)+1
  z['t'][k-1]=float(r['med_ns'])*1e-9
 assert len(data)==246
 out=[]
 for b in BANDS:
  data0={i:r for i,r in data.items() if r['b']==b};prior={}
  for f in range(4):
   a=[r for r in data0.values() if r['f']!=f]
   t=[statistics.mean(r['t'][k] for r in a) for k in range(15)]
   q=[statistics.mean(r['L']>=j for r in a) for j in range(1,16)]
   rho=max((1+sum(q[:k]))/t[k-1] for k in range(1,16))
   prior[f]=[q,[rho*x for x in t]]
  for name in ('Fixed3','Feed0','Feed5'):
   N=T=long=explore=0;on={}
   for (key,i),r in sorted(data0.items()):
    if name=='Fixed3':k=3
    else:
     if key not in on:on[key]=Feedback(*prior[r['f']],variants()[name]['epsilon'],key,'r1')
     k,g,e=on[key].select();explore+=int(e)
     on[key].observe(k,min(r['L'],k))
    N+=1+min(r['L'],k);T+=r['t'][k-1];long+=int(k>=4)
   if name=='Fixed3':ref=N/T
   out.append(dict(band=b,method=name,anchors=len(data0),gross_proxy_tps=N/T,gross_delta_pct=100*(N/T/ref-1),depth4plus=long,explore=explore))
 write(ROOT/'public_proxy.csv',out)
if __name__=='__main__':run(Path(sys.argv[1]))
