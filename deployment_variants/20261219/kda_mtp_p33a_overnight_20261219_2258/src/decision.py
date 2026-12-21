"""Real online decision vs. a preset action from identical committed states.
The offline evaluator owns labels. Only logits and prior completed (k,L) reach choose().
"""
from shared import hist,groups,read
from runner import mode
import torch
from time import perf_counter_ns as ns

def setup(on):
 d=on.seg
 on.graphline={};on.arm_id='E';on.forced=None
 on.bank=read('frozen/short.json')
 on.controller_key=None
 on.adaptive=None
 on.recent=d.values.new_zeros(10)
 on.hist_cpu=torch.empty(10,pin_memory=True)
 on.hist_array=on.hist_cpu.numpy()
 on.w={};on.sgraph={};on.prob=d.values.new_zeros(1)
 for m in (1,2):
  for g,cols in groups(m).items():
   if (m,g) not in ((1,'F0'),(2,'F1')):continue
   key=g+'_'+str(m)
   on.w[key]=[d.values.new_zeros(len(cols)) for _ in range(3)]+[d.values.new_zeros(2)]
   on.w[key][1].fill_(1)
   on.sgraph[key]=d._graph(lambda:score(on,key,g,m))
   if mode=='probe' and key in ('F1_2','F2_2'):
    e=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(3)]
    on.graphline[key]=d._graph(lambda:score(on,key,g,m,e)),e
 import inference33
 inference33.init(on)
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
 import inference33
 inference33.bind(on,key)
 on.controller_key=key
def score(on,key,g,m,e=None):
 if e:e[0].record()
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
 if e:e[1].record()
 mu,sd,w,param=on.w[key]
 # Store the probability in unused feature slot 5 without a second GPU launch.
 dst=s.values[0,m-1,5:6]
 dst.copy_((((x-mu)/sd).clamp(-12,12).dot(w)+param[0]).sigmoid().view(1))
 on.answer.copy_((dst[0]>param[1]).long())

 if e:e[2].record()

def choose(on):
 tag=on.adaptive
 assert (tag in ('DF0','OF1') or tag in on.hp) and on.forced is None
 if tag=='DF0':
  on.sgraph['F0_1'].replay()
  go=int(on.answer.item())
  on.cur['actions'].append([1,go,1+go])
  if not go:return 1
 on.seg.stage(1,2)
 if tag=='DF0':return 2
 on.sgraph[tag if tag in on.hp else 'F1_2'].replay()
 import ahead
 return ahead.queue(on)
