"""No model answers or training. Reproduce device/head discrepancies with retained confidence rows."""
from lib4 import *
from reference import *
from kda_r8_one_read import OLD as PRIOR
import device43 as gpu,torch,types
from math4 import predict
assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==os.environ['P2_GPU_UUID']
gpu.current=lambda *a:None
base=read(D/'frozen/models.json')['C3'];trained=read(D/'bundle/models.json')
o=types.SimpleNamespace()
o.seg=types.SimpleNamespace(values=torch.zeros((1,15,8),device='cuda'))
z=o.seg.values.new_zeros
o.pl=z((14,2,15));o.price=z(15);o.fee=z(15)
o.weights=[[z(35),z(35).fill_(1),z((35,2)),z(2)] for _ in range(14)]
o.mask=z((14,2),dtype=torch.bool)
o.word=z((),dtype=torch.int32);o.bundle=trained
o.models=base
o.head={m:[z(shape) for shape in [(m,),(m,),(m,15),(15,)]] for m in range(1,15)}
meta=md()
def choose(key,tag):
 s=meta[key];f=s['fold'];b=band(s);o.bound=(key,tag,f,b)
 for m,head in o.head.items():
  for val,name in zip(head,('mean','std','w','b')):val.copy_(val.new_tensor(base[f]['heads'][str(m)][name]))
o.choose=choose
def check():
 x=read(D.parent/PRIOR/'frozen/panel.json')
 row=next(r for r in x if r['key']=='v3-speed32-110' and r['anchor']==6)
 gpu.bind(o,row['key'],'D0')
 o.seg.values[0,:,0].copy_(z(15).new_tensor(row['prob']))
 f=str(row['fold']);b=row['band'];m=1
 q=calibrated(predict(row['prob'],base[f]['heads'],m),*np.asarray(trained[f]['cal'][b][m-1],'f'))
 h,val=features(q,np.asarray(trained[f]['prices'][b]['charge'],'f'),m)
 mu,sd,w,bias=[np.asarray(x,'f') for x in trained[f]['d2']['D0'][m-1]]
 gold=((h-mu)/sd).clip(-12,12)@w+bias
 def compare(values,g,mask,m,buf):
  print('errors',float(np.max(np.abs(values.cpu().numpy()-val))),float(np.max(np.abs(g.cpu().numpy()-gold))), 'g',g.tolist(),'ref',gold.tolist())
  encode(values,g,mask,m,buf)
 mm=torch.addmm
 def debug(b,x,u):
  out=mm(b,x,u)
  if x.shape[-1]==35:
   ref=((h-mu)/sd).clip(-12,12)
   actual=x[0].cpu().numpy()
   print('delta components',np.where(abs(actual-ref)>.0005)[0].tolist(),'mm vs independent',float(np.max(abs(actual@w+bias-out.cpu().numpy()))))
   print('elementwise',((x[0,:,None]*u).sum(dim=0)+b).tolist(), 'bias error',np.max(abs(b.cpu().numpy()-bias)))
  return out
 torch.addmm=debug
 encode=gpu.encode
 gpu.encode=compare;gpu.decision(o,m,1);gpu.encode=encode;torch.addmm=mm
 print('eager',decode(int(o.word),m))
 s=torch.cuda.Stream();s.wait_stream(torch.cuda.default_stream())
 with torch.cuda.stream(s):
  graphs={}
  for m in range(1,15):
   gpu.decision(o,m,1)
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):gpu.decision(o,m,1)
   graphs[m]=graph
 torch.cuda.synchronize()
 bad=Counter()
 for row in x:
  f=str(row['fold']);b=row['band']
  o.seg.values[0,:,0].copy_(o.seg.values.new_tensor(row['prob']))
  for arm in ['B','C','D','D0']:
   gpu.bind(o,row['key'],arm)
   k,path=route(row['prob'],base[f],trained[f],b,arm)
   for a in path:
    graphs[a[0]].replay()
    if decode(int(o.word),a[0])!=a:bad[arm]+=1;break
 print('disagree',dict(bad))
 return not bad
if '--sglang' in sys.argv:
 from sglang.srt.batch_invariant_ops.batch_invariant_ops import enable_batch_invariant_mode
 enable_batch_invariant_mode()
if '--det' in sys.argv:torch.use_deterministic_algorithms(True)
z0=torch.arange(1.,16.,device='cuda')
print('mean of 1..15, explicit and aten',float(z0.sum()/15),float(z0.mean()))
ok=check()
if '--strict' in sys.argv:assert ok
