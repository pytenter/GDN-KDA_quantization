from stage4 import *
import numpy as np,copy
def freeze(p,d):
 if Path(p).exists():assert rd(p)==json.loads(json.dumps(d)),p
 else:dump(p,d)
def anchors():
 plans={}
 for i in range(2):
  r=cases('p1ar',i)
  for (k,m), (u,_) in r.items():
   n=len(u['ids']);avail=n-32
   cnt=max(0,min(4,(avail+15)//16))
   plans[k]=[1+int((n-32)*j/cnt) for j in range(cnt)]
 assert len(plans)==8
 freeze('anchors.json',plans);print('anchors',plans)
def checkfork(i,tag,diag=False):
 refs=cases('p1ar',i)
 table=cases(tag,i);ans=[]
 for (k,m),u in table.items():
  compare(refs[k,'ar'],u)
  prompt=rd('input-tokens.json')[k]['input_ids']
  cap=rd('anchors.json')[k]
  seen=[]
  for file in sorted(Path('out/'+tag+str(i)+'/cross').glob('*-'+k+'-*.json')):
   v=rd(file);n=v['generated']
   assert v['finished'] and v['prefix']==hh(prompt+u[0]['ids'][:n]) and v['protocol']==u[0]['protocol']
   assert len(v['rows'])==(24 if diag else 45) and len(v['diag'])==(2 if diag else 15)
   assert all(z['output']==u[0]['ids'][n:n+z['n']] and z['graph'] and z['verify_width']==z['k']+1 for z in v['rows']+v['diag'])
   assert all(not z['events'] for z in v['rows']) and all(z['events'] for z in v['diag'])
   assert len(v['plan'])==1 and 0<=n-v['plan'][0]<16
   assert len({(z['method'],z['variant'],z['repeat']) for z in v['rows']})==len(v['rows'])
   seen+=v['plan'];ans.append(v)
  assert sorted(seen)==cap,(k,seen,cap)
 return ans
def price(tag):
 book=sum([checkfork(i,tag) for i in range(2)],[])
 cfg=rd('config.json');prev=rd('price9.json')
 out={};z=np.arange(1,16)
 for g in prev:
  sub=[d for d in book if d['group']==g]
  h=np.array([[[r['wall_ns']*1e-9 for r in d['rows'] if r['k']==k] for k in z] for d in sub])
  y=np.array([[next(r['n'] for r in d['rows'] if r['k']==k) for k in z] for d in sub])
  assert h.shape==(len(sub),15,3)
  t=h.mean(2);c=t.mean(0);r=y.sum(0)/t.sum(0);rho=float(r.max())
  def report(c,rho):
   a,b=np.polyfit(z,c,1)
   return dict(rho=rho,raw_s=list(c),slope_s=a,intercept_s=b,charge=list((a*z+b)*rho),marginal_tokens=a*rho)
  before=report(prev[g]['c'],prev[g]['rho']);after=report(c,rho)
  base=cfg['live'][g]['linear11'];q=copy.deepcopy(base)
  for m in range(1,15):
   assert np.allclose(base['total'][str(m)],before['charge'][m-1:],rtol=0,atol=1e-12)
   q['total'][str(m)]=after['charge'][m-1:]
  assert q['heads']==base['heads'] and base['feature']=='F1b' and base['steps']==[]
  cfg['live'][g]['linearM211']=q
  cfg['methods'][g].append('linearM211')
  out[g]=dict(M1=before,M2=after,n=len(sub),k_rho=int(r.argmax()+1))
  print(g,len(sub),int(r.argmax()+1),rho,before['marginal_tokens'],after['marginal_tokens'])
 freeze('prices.json',out);freeze('two.json',cfg)
def confirm(i,part):
 keys=[k for k,v in Q.items() if v['panel']=='confirm']
 wins=rd('champions.json')
 plan=[]
 if i:keys=keys[::-1]
 for j,k in enumerate(keys):
  group=Q[k]['entropy']+'_'+Q[k]['band']
  # Pair opposite orders on the two cards, balanced across the eight prompts.
  a=['fixed'+str(wins[group]),'linear11','linearM211']
  j0=(7-j if i else j);a=a[j0%3:]+a[:j0%3]
  if (j0//3+i)%2:a=a[::-1]
  plan.extend((k,m) for m in a)
 if part=='ar':go('confirmAR',i,'ar',1024,[(k,'ar')for k in keys],'two.json')
 if part=='test':go('confirmSpec',i,'q4natural',1024,plan,'two.json')
def final(i):
 ref=cases('confirmAR',i);tests=cases('confirmSpec',i)
 assert len(ref)==8 and len(tests)==24
 for (k,m),r in tests.items():compare(ref[k,'ar'],r)
 return ref|tests
def run(i,kind,name):
 if kind in ('fork','cost'):
  go(name,i,'q4'+kind,512,[(k,'linear11')for k in screen(i)],'config.json' if kind=='fork' else 'two.json')
  rr=checkfork(i,name,kind=='cost')
  print('validated',name,i,len(rr),sum(len(x['rows']) for x in rr))
 if kind=='m2':
  k=screen(i)[0 if i==0 else 3]
  go(name,i,'p1check',96,[(k,'linearM211')],'two.json')
  validate0(i,'qual2ar',name)
 if kind=='confirm':
  for part in (['ar','test'] if not i else ['test','ar']):confirm(i,part)
  final(i)
if __name__=='__main__':run(int(sys.argv[1]),*sys.argv[2:4])
