"""Isolated adaptation. All four experimental labels use C5-11, no controller redesign."""
from lib4 import *
def install(src,stage,patch):
 for f in ('evaluate4.py','cost4.py','math4.py'):shutil.copyfile(D/f,src/f)
 patch('single.sh','mkdir -p "$TMPDIR"','export SGLANG_CACHE_DIR="$PWD/cache/sglang" TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor"\nmkdir -p "$TMPDIR"')
 patch('controller.py',"  self.models=read('results/models.json')","""  from lib4 import D as root,sha
  assert sha(root/'frozen/models.json')==read(root/'frozen/ready.json')['model']
  self.variants=read(root/'frozen/models.json')
  self.models=self.variants['C0']
  self.bound=None""")
 patch('controller.py',"  self.bind(next(k for k,q in self.meta.items() if k in self.models[q['fold']]['test']))","""  self.bank={}
  for tag,params in self.variants.items():
   for f,model in params.items():
    self.bank[tag,f]=({m:[v.new_tensor(model['heads'][str(m)][name]) for v,name in zip(head,('mean','std','w','b'))] for m,head in self.head.items()},
       {b:self.price.new_tensor(x['charge']) for b,x in model['cost'].items()})
  self.choose(next(iter(self.meta)),'C0')""")
 p=src/'controller.py';s=p.read_text()
 patch('controller.py',s[s.index(' def bind('):s.index(' def decide(')],""" def choose(self,key,label):
  assert label in self.variants
  self.models=self.variants[label]
  self.tag=label
  self.bind(key)
 def bind(self,key):
  q=self.meta[key];fold=q['fold'];band={'speed8':'8K','speed32':'32K'}[q['group']]
  model=self.models[fold];assert key in model['test'] and key not in model['train']+model['external']
  self.bound=(key,self.tag,fold,band)
  heads,price=self.bank[self.tag,fold]
  self.price.copy_(price[band])
  for m,head in self.head.items():
   for v,z in zip(head,heads[m]):v.copy_(z)
 def prefill(self,key,label):
  self.train_key=key
  self.keep=label in self.variants or label in ('Segmented3','probe','warmseg')
  if label in self.variants and self.bound[:2]!=(key,label):self.choose(key,label)
""")
 s=(src/'worker.py').read_text()
 patch('worker.py',s[s.index("  if tag in ('audit','time')"):s.index(" Worker.forward_batch_generation=start")],"""  if label=='probe':
   assert mode=='diag'
   import cost4
   k=cost4.stage(worker,b,a,kw,control,online,launch,key,i)
   online.arm(str(k));out=launch(worker,b,*a,**kw)
   if control.get('gap_one'):assert int(out.accept_lens[0])==1 and int(out.next_token_ids.flatten()[0])==control['boundary_token']
   control['force']=None
   return out
  control['inspect']=False
  online.preset=None
  if label in online.variants:
   assert online.bound[:2]==(key,label) and online.keep
   online.arm('C')
  elif label in ('Segmented3','warmseg'):
   online.preset=3 if label=='Segmented3' else int(tag[1:])
   online.arm('Q')
  else:
   assert label=='Native3' or label.isdigit()
   online.arm('3' if label=='Native3' else label)
  out=launch(worker,b,*a,**kw)
  if i==0:out.p2.update(controller=online.code,group=label,bound=online.bound if online.code=='C' else None,preset=online.preset)
  online.preset=None
  return out
""")
