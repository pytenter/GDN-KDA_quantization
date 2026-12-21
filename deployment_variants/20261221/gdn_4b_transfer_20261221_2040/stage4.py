from jobs4 import *
import collections,math,array
def hh(x):return hashlib.sha256(array.array('I',x).tobytes()).hexdigest()
def cases(name,i):
 tag=name+str(i)
 p=Path('out')/tag
 a=rd(p/'manifest.json')
 assert a['schedule']==tag and a['protocol']==sha(Path('plans')/(tag+'.sources'))
 assert a['gpu']=='NVIDIA GeForce RTX 4090' and a['sglang']=='0.5.19' and a['ring']==32
 assert a['model']=='Qwen/Qwen3.5-4B' and a['natural_stop']
 assert rd(p/'complete.json')['requests']==len(a['executions'])
 res={}
 for k,m,r in a['executions']:
  g=Q[k]['band']
  j=f'early:{g}:{k}:{m}:{r}.json';x=rd(p/'requests'/j)
  assert (k,m) not in res and x['input_sha256']==Q[k]['input_sha256']
  assert x['output_sha256']==hh(x['ids']) and x['input_tokens']==Q[k]['n']
  assert len(x['ids'])==x['output_tokens']==x['decode_tokens']+x['first_tokens']
  assert x['protocol']==a['protocol'] and 0<x['output_tokens']<=x['limit']==a['limits'][k+':'+m]
  assert x['finish']['type'] in ('stop','length') and (x['finish']['type']!='length' or x['output_tokens']==x['limit'])
  assert not set(x['ids'][:-1])&{248044,248046}
  x.update(gpu=i,groupid=Q[k]['entropy']+'_'+g,entropy=Q[k]['entropy'])
  rs=[]
  if m!='ar':
   assert sha(p/'rounds'/j)==x['rounds_sha256']
   rs=rd(p/'rounds'/j)
   pos=1
   for y in rs:
    d=y['k'];n=y['after']-y['before']
    assert y['graph'] and y['verify_width']==d+1 and y['before']==pos
    assert 1<=n<=y['accepted']+1<=d+1 and (n==y['accepted']+1 or y['after']==len(x['ids']))
    if m.startswith('fixed'):assert d==int(m[5:]) and not y['actions'] and y['bursts']==[d-1]
    if m.startswith('linear'):assert 2<=d<=15 and y['actions'][-1]==d
    if 'argmax' in y:assert y['argmax'][:n]==x['ids'][pos:pos+n] and y['raw_emitted'][:n]==y['argmax'][:n]
    pos+=n
   assert pos==len(x['ids'])
  res[k,m]=x,rs
 return res
def compare(ref,y):
 a=ref[0];b,rr=y
 assert a['method']=='ar' and a['gpu']==b['gpu']
 for key in ['input_sha256','ids','output_sha256','output_tokens','finish','limit']:
  if a[key]!=b[key]:
   raise ValueError((a['key'],b['method'],key,next((i for i,(x,z) in enumerate(zip(a['ids'],b['ids']))if x!=z),min(len(a['ids']),len(b['ids'])))))
def validate0(i,ar,sp):
 ref=cases(ar,i);mat=cases(sp,i)
 c=collections.Counter()
 for (k,m),v in mat.items():
  compare(ref[k,'ar'],v)
  for y in v[1]:
   assert 'argmax'in y
   c['total']+=1;c['flush']+=y['ring_before'][2]
   c['first' if not y['accepted'] else 'full' if y['accepted']==y['k'] else 'partial']+=1
   c['checks']+=len(y.get('checked_actions',[]))
   c['wrap']+=int(y['ring_before'][1]>y['ring_after'][1])
 print('P0',i,dict(c),flush=True)
 return c
def scan(i):
 keys=screen(i)
 go('p1ar',i,'ar',512,[(k,'ar') for k in keys])
 jobs=[]
 for t,k in enumerate(keys):
  seq=[1+(j*7+4*t)%15 for j in range(15)]
  if i:seq.reverse()
  jobs.extend((k,f'fixed{x}') for x in seq)
 go('p1n',i,'q4screen',512,jobs)
 check1(i)
def check1(i):
 a=cases('p1ar',i);b=cases('p1n',i)
 assert len(a)==4 and len(b)==60
 for (k,m),v in b.items():compare(a[k,'ar'],v)
 return a|b
def lock():
 wins={}; results={}
 for i in (0,1):
  r=check1(i)
  for (k,m),(x,tr) in r.items():
   if m!='ar':results.setdefault(x['groupid'],{}).setdefault(int(m[5:]),[]).append(x['decode_tokens']/x['decode_seconds'])
 for g,m in results.items():
  assert len(m)==15 and all(len(v)==2 for v in m.values())
  wins[g]=min(m,key=lambda j:(-math.prod(m[j]),j))
  print(g,wins[g],math.sqrt(math.prod(m[wins[g]])))
 assert len(wins)==4
 if Path('champions.json').exists():assert wins==rd('champions.json')
 else:dump('champions.json',wins)
 return wins
if __name__=='__main__':
 if sys.argv[1]=='scan':scan(int(sys.argv[2]))
 if sys.argv[1]=='lock':lock()
