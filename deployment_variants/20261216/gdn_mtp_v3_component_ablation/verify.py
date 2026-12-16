from base import *
from statistics import median
import subprocess
def verify():
 assert hashlib.sha256((inp/'final-controller.json').read_bytes()).hexdigest()==read(inp/'manifest.json')['controller']
 for h in (inp/'SHA256SUMS').read_text().splitlines():
  v,n=h.split('  ');assert hashlib.sha256((inp/n).read_bytes()).hexdigest()==v
 probes=rows=seen=0
 for g in GG:
  r=read(inp/f'{g}.json');pr=spec(g,0)
  for b in range(1,15):
   assert abs(median(t['host_s'] for t in r['checks'] if t['method']=='utility' and t['b']==b)-pr['fee'][b])<1e-11
  v={(i,j):median(a['segment_ms'] for a in r['pieces'] if a['start']==i and a['end']==j)*.001 for j in range(2,16) for i in range(1,j)}
  for b in range(2,15):
   for k in range(b+1,16):assert abs(pr['delta'][b][k]-(v[1,b]+v[b,k]-v[1,k]))<1e-12
 for j in [-1,0,1,2]:
  data0=csvin(u/f'matrix{j}.csv');assert len(data0)==720
  ids=set()
  for row in data0:
   phase=row['phase'];name=row['method'];g=row['group']
   assert (phase,name,g) not in ids;ids.add((phase,name,g))
   r=np.load(u/f'panel{j}'/f'{phase}_{name}.npz');mask=G[r['i']]==g
   i=r['i'][mask];assert np.array_equal(i,I(g))
   k=r['k'][mask];p=r['path'][mask].astype(int);n=r['n'][mask];t=r['t'][mask]
   assert np.array_equal(pick(Y[i],k),n) and np.array_equal(n,np.minimum(L[i],k)+1)
   ctrl=r['ctrl'][mask];seg=r['seg'][mask]
   np.testing.assert_allclose(t,pick((T if j==-1 else H[:,:,j])[i],k)+ctrl+seg,atol=1e-11)
   assert abs(rate(n,t)-float(row['tok_s']))<1e-8
   if phase=='P2' and name.endswith('_C0'):
    assert not p.any() and not ctrl.any() and not seg.any()
   else:
    d=spec(g,0);delta=np.array(d['delta']);fee=np.array(d['fee']);cur=np.zeros(len(i),int);prev0=np.zeros(len(i),int);paid=np.zeros(len(i));split=np.zeros(len(i))
    assert not p[:,15].any() and not p[:,0].any() and (p!=0).any(1).all()
    for m in range(1,15):
     act=p[:,m];used=act!=0
     assert not ((cur<0)&used).any()
     assert np.all((cur[used]==0)|(cur[used]==m))
     paid[used]+=fee[m-prev0[used]];prev0[used]=m
     end=np.where(act>0,act,m-act)
     assert (end[used]>=m).all() and (end[used]<=15).all()
     split[used]+=delta[m,end[used]]
     term=used&((act>0)|(end==(int(row['Kmax']) if phase=='P6' else 15)))
     assert (k[term]==end[term]).all()
     cur[used]=end[used];cur[term]=-1
     if phase=='P3' and name.split('_')[-1][1]=='0':assert np.all(act[act>0]==m)
     if phase=='P3' and name.endswith('0'):assert not (act< -1).any()
    assert (cur==-1).all(),(phase,name,g)
    if phase=='P7':paid=(p!=0).sum(1)*int(row['us'])*1e-6
    np.testing.assert_allclose(paid,ctrl,atol=1e-11)
    np.testing.assert_allclose(split,seg,atol=1e-11)
   probes+=len(i);rows+=1;seen+=np.count_nonzero(p);r.close()
 official={'P10_A':[143.148,142.000],'P10_B':[142.886,141.801],'P10_C':[142.084,142.014],'P4_S4':[142.602,141.894],'P4_S14':[143.225,141.781]}
 for k,expected in official.items():
  r=np.load(u/'panel-1'/(k+'.npz'))
  for g,target in zip(GG,expected):assert abs(rate(r['n'][I(g)],r['t'][I(g)])-target)<.00051
 d=csvin(w/'paired.csv');assert sum(bool(x['p_holm']) for x in d)==18
 for f in src.rglob('*.py'):compile(f.read_text(),str(f),'exec')
 for f in [u/'gpu/src'/a for a in ['online3.py','dispatch3.py','v3_segments.py']]:
  if f.exists():compile(f.read_text(),str(f),'exec')
 for p in [src/'gpu/gpu.sh',src/'run.sh']:subprocess.run(['bash','-n',str(p)],check=True)
 out=dict(checked_summary_rows=rows,policy_prefix_entries=probes,decisions=seen,real_prefixes=N,real_prompt_ids=len(set(ID)),controller_sha='match',raw_clock_entries=H.size,online_historical_rows=len(csvin(inp/'requests.csv')),new_gpu_runs=0)
 js(w/'audit.json',out);print(out)
if __name__=='__main__':verify()
