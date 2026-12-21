"""Immutable project inputs only. The attachment has no separate fold allocator."""
from pathlib import Path
import hashlib,json,csv,sys,itertools,collections
def h(x):return hashlib.sha256(x).hexdigest()
def read(f):return json.loads(Path(f).read_bytes())
def rows(f):return list(csv.DictReader(open(f)))
def save(f,d):
 with open(f,'w',newline='') as a:
  c=csv.DictWriter(a,list(d[0]));c.writeheader();c.writerows(d)
def put(f,d):Path(f).write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
def original(f):
 p={k:r for k,r in read(f).items() if r['panel']=='main'}
 t=rows('fixed/training.csv');e=rows('fixed/extra_inputs.csv')
 o={x['key']:x for x in rows('fixed/inputs.csv')}
 assert len(p)==128 and len(t)==len(e)==128 and o.keys()<=p.keys() and len(o)==32
 for x,y in zip(t,e):
  assert all(y[k]==v for k,v in x.items()) and x['role']=='train'
 for name in ('key','prompt_id','text_sha256','input_sha256'):
  assert len({r[name] for r in list(p.values())+t})==256,name
 models=read('fixed/models.json')
 mm=read('fixed/gdn_methods.json');assert mm['dv_grid']==[.7,.8,.85,.9] and mm['spec_grid']==[.1,.3,.5,.7,.9]
 result=[]
 for g in ('speed8','speed32'):
  for en in ('low','high'):
   a=[k for k,r in p.items() if r['group']==g and r['entropy']==en]
   new=sorted(set(a)-o.keys(),key=lambda k:h(('446|'+p[k]['prompt_id']).encode()))
   assert len(a)==32 and len(new)==24
   for k in sorted(a):
    r=p[k];old=k in o
    if old:
     z=o[k]
     assert all(z[v]==r[v] for v in ('group','entropy','prompt_id','text_sha256')) and z['qwen_sha256']==r['input_sha256']
     fold=int(z['fold']);assert k in models[str(fold)]['test']
    else:
     fold=new.index(k)%4
     assert all(k not in x['test']+x['train']+x['external'] for x in models.values())
    model=models[str(fold)]
    assert k not in model['train']+model['external'] and set(model['external'])=={x['key'] for x in t}
    result.append(dict(key=k,group=g,entropy=en,fold=fold,gdn_fold=r['fold'],source='prior32' if old else 'added96',prompt_id=r['prompt_id'],text_sha256=r['text_sha256'],qwen_sha256=r['input_sha256']))
 assert sum(int(r['gdn_fold'])!=r['fold'] for r in result if r['source']=='prior32')==10
 count=collections.Counter((r['group'],r['entropy'],r['source'],r['fold']) for r in result)
 assert len(count)==32 and all(v==(2 if k[2]=='prior32' else 6) for k,v in count.items())
 save('fixed/main.csv',result)
 print('IDs, SHA, training isolation, KDA fold membership, 10 mismatches and balanced 6/2 assignments PASS')
def schedule(rr):
 devices=[[],[]]; counts=collections.Counter()
 for cell,g in itertools.groupby(sorted(rr,key=lambda x:(x['group'],x['entropy'],x['fold'],x['source'],x['key'])),key=lambda x:(x['group'],x['entropy'],x['fold'],x['source'])):
  group=list(g);assert len(group) in (2,6)
  for j,z in enumerate(group):
   device=(j+int(z['fold'])+(z['entropy']=='high'))%2
   devices[device].append(z)
 panel=[]
 for gpu,zz in enumerate(devices):
  buckets=collections.defaultdict(list)
  for z in zz:buckets[z['group'],z['entropy']].append(z)
  ordered=[]
  for j in range(len(zz)//4):
   for cell in [('speed32','high'),('speed8','low'),('speed32','low'),('speed8','high')]:
    ordered.append(buckets[cell][j])
  batches=[]
  for i in range(0,len(ordered),8):
   chunk=ordered[i:i+8];ar=[];spec=[]
   for j,z in enumerate(chunk,i):
    ar.append((z,'A'))
    start=(j+gpu*3)%6
    spec.extend((z,'BCDEFG'[(start+b)%6]) for b in (0,1,5,2,4,3))
   batches.extend([ar,spec] if (i//8+gpu)%2==0 else [spec,ar])
  for rep in (1,2):
   seq=batches if rep==1 else [u[::-1] for u in batches[::-1]]
   for batch,u in enumerate(seq):
    for z,m in u:
     counts[gpu]+=1
     panel.append(dict(seq=counts[gpu],gpu=gpu,rep=rep,batch=batch,method=m,key=z['key'],source=z['source'],band='8K' if z['group']=='speed8' else '32K',entropy=z['entropy'],fold=z['fold'],id=f"{z['key']}-{m}-r{rep}"))
 assert len(panel)==len(set(x['id'] for x in panel))==14*len(rr)
 for z in rr:
  sub=[r for r in panel if r['key']==z['key']]
  assert len(set(x['gpu'] for x in sub))==1 and [x['method'] for x in sub[:7]]==[x['method'] for x in sub[7:]][::-1]
 return panel
if __name__=='__main__':
 original(sys.argv[1])
 for n in [32,128]:
  p=schedule([r for r in rows('fixed/main.csv') if n==128 or r['source']=='prior32'])
  print(n,len(p),collections.Counter(r['gpu'] for r in p));save('fixed/plan%d.csv'%n,p)
