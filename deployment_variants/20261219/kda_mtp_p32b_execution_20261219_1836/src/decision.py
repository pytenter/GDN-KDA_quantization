"""Real online decision vs. a preset action from identical committed states.
The offline evaluator owns labels. Only logits and prior completed (k,L) reach choose().
"""
from shared import hist,groups,read
from runner import mode
import torch
from time import perf_counter_ns as ns

def setup(on):
 d=on.seg
 on.bank=read('frozen/short.json')
 on.controller_key=None
 on.adaptive=None
 on.recent=d.values.new_zeros(10)
 on.hist_cpu=torch.empty(10,pin_memory=True)
 on.hist_array=on.hist_cpu.numpy()
 on.w={};on.sgraph={};on.prob=d.values.new_zeros(1)
 for m in (1,2):
  for g,cols in groups(m).items():
   if m==1 and g=='F1':continue
   key=g+'_'+str(m)
   on.w[key]=[d.values.new_zeros(len(cols)) for _ in range(3)]+[d.values.new_zeros(2)]
   on.w[key][1].fill_(1)
   on.sgraph[key]=d._graph(lambda:score(on,key,g,m))
def bind(on,key):
 if on.controller_key==key:return
 row=on.meta[key]
 band=row['group'][5:]+'K';bank=on.bank[row['fold']]
 assert key in bank['test'] and key not in bank['train']
 for name,(mu,sd,w,param) in on.w.items():
  model=bank['models'][name];m=model['m']
  assert model['features']==groups(m)[name.split('_')[0]]
  for t,k in [(mu,'mean'),(sd,'scale'),(w,'coef')]:t.copy_(t.new_tensor(model[k]))
  param.copy_(param.new_tensor([model['bias'],bank['cost'][band]['q'+str(m+1)]]))
 on.controller_key=key
def score(on,key,g,m):
 s=on.seg
 if g in ('F0','F1','F2'):
  from p1_kernel import current
  for j in range(m-1 if g=='F0' else 0,m):current(s,j)
 else:s._stats(0,m)
 p=s.values[0,:m,0]
 fields=[p[-1:]]
 if m==2 and g!='F0':
  fields.extend((p[:1],p.log().sum().view(1),p.min().view(1),(p[0:1]+p[1:2])*0.5))
 if g not in ('F0','F1'):fields.append(on.recent)
 if g in ('H','F3'):fields.append(s.values[0,:m,4])
 if g in ('M','F3'):fields.append(s.values[0,:m,2])
 if g in ('G','F3'):fields.append(s.values[0,:m,3])
 x=torch.cat(fields) if len(fields)>1 else fields[0]
 mu,sd,w,param=on.w[key]
 on.prob.copy_((((x-mu)/sd).clamp(-12,12).dot(w)+param[0]).sigmoid().view(1))
 on.answer.copy_((on.prob[0]>param[1]).long())

def choose(on):
 s=on.seg;tag=on.adaptive
 if tag[0]=='D':steps=[1];g=tag[1:]
 elif tag[0]=='E':steps=[2];g=tag[1:];s.stage(1,2)
 else:assert tag=='CF2';steps=[1,2];g='F2'
 if g not in ('F0','F1'):
  on.hist_array[:]=hist(on.previous)
  on.recent.copy_(on.hist_cpu,non_blocking=True)
 for m in steps:
  on.sgraph[g+'_'+str(m)].replay()
  go=int(on.answer.item());k=m+go
  on.cur['actions'].append([m,go,k])
  if go:s.stage(m,k)
  else:break
 return k

def qualify(on,key,name,row,h):
 # Reconstruct in CPU double from the observed, causally available values.
 # No labels or next-token references. Outside the timing loop.
 import math
 if name in ('OLD','CF2'):return
 m=1 if name.startswith('D') else 2
 group=name[1:]
 bank=on.bank[on.meta[key]['fold']]
 model=bank['models'][group+'_'+str(m)]
 band=on.meta[key]['group'][5:]+'K'
 price=bank['cost'][band]['q'+str(m+1)]
 start=m-1 if group=='F0' else 0
 data=on.seg.values[0,start:m,:5].tolist()
 v=[data[-1][0]]
 if m==2 and group!='F0':
  p=[a[0] for a in data]
  v.extend([p[0],sum(map(math.log,p)),min(p),sum(p)/len(p)])
 if group not in ('F0','F1'):v.extend(h)
 for f,i in [('H',4),('M',2),('G',3)]:
  if group in ('F3',f):v.extend(x[i] for x in data)
 val=model['bias']+sum(w*min(12,max(-12,(x-mu)/sd)) for x,mu,sd,w in zip(v,model['mean'],model['scale'],model['coef'],strict=True))
 prob=1/(1+math.exp(-val))
 row['cpu_error']=abs(prob-row['value'])
 assert row['cpu_error']<5e-5,(key,name,row['value'],prob)
 assert row['k']==m+int(prob>price),(key,name,row['k'],prob,price)

def paired(on,z,execute,same,past,tag):
 bind(on,z['key'])
 on.previous=past[-8:]
 assert len(on.previous)==min(z['turn'],8)
 methods=['CF2'] if mode=='combo32' else ['D'+g for g in groups(1) if g!='F1']+['E'+g for g in groups(2)]+['OLD']
 if mode=='combo32' and tag!='smoke' and on.meta[z['key']]['group'][5:]+'K' not in read('frozen/eligible.json'):return
 # The pilot is run via the original 01-K4 graph and action readback.
 def live(name,kind,rep=-1):
  return execute('F' if name=='OLD' else 'Q',kind=kind,rep=rep,choice=None if name=='OLD' else name)
 z['history']=hist(on.previous)
 ref={}
 for name in methods:
  test=live(name,'qualification')
  test['policy']=name;test['value']=float(on.prob.item()) if name!='OLD' else None
  qualify(on,z['key'],name,test,z['history'])
  k=test['k']
  assert k in ((1,2) if name[0]=='D' else (2,3) if name[0]=='E' else (1,2,3) if name=='CF2' else (1,2,3,4))
  ref[name]=test
  preset=execute('Q',k,'validation')
  preset['policy']=name
  same(test,preset)
  if tag=='smoke':
   a=live(name,'check');b=execute('Q',k,'check')
   same(a,b,'k n N raw_hash state conv target_kv draft_kv next_seed chain score_sha'.split())
 if tag=='smoke':return
 for rep in range(3):
  offset=(z['turn']+rep*5)%len(methods)
  order=methods[offset:]+methods[:offset]
  if rep==1:order.reverse()
  for j,name in enumerate(order):
   k=ref[name]['k']
   for variant in (['live','preset'] if (j+rep+z['turn'])%2 else ['preset','live']):
    if variant=='live':row=live(name,variant,rep)
    else:row=execute('Q',k,variant,rep)
    row['policy']=name
    same(ref[name],row)
