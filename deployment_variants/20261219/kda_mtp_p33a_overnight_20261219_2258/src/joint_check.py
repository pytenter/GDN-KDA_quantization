"""Independent CPU reconstruction. Only an observed p1, and if present p2, are legal."""
import math
METHODS=['P2','P3','DF0','OF1']+[b+'_'+m for b in ['LC','LD','MC','MD'] for m in 'C0 H1 H2 H3 H4 H5'.split()]
def route(name):
 if name in ('P1','P2','P3'):return int(name[1]),None,'A'
 if name=='DF0':return None,'DF0','E'
 if name=='OF1' or ('_' in name and name in METHODS):return None,name,'O'
 raise ValueError(name)
def evaluate(bank,key,meta,m,obs):
 b=bank[str(meta[key]['fold'])]
 assert key in b['test'] and key not in b['train']
 model=b['models']['F0_1' if m==1 else 'F1_2']
 assert len(obs)==m and all(0<p<=1.000001 for p in obs)
 a=obs[0]
 if m==1:x=[a]
 else:
  t=obs[1]
  x=[t,a,math.log(a)+math.log(t),min(a,t),(a+t)*0.5]
 score=model['bias']+sum(w*max(-12.,min(12.,(p-u)/s)) for p,u,s,w in zip(x,model['mean'],model['scale'],model['coef'],strict=True))
 return 1/(1+math.exp(-score)),b['cost'][meta[key]['group'][5:]+'K']['q'+str(m+1)]
def check(bank,meta,key,name,k,actions,obs,values,gate):
 preset,_,arm=route(name)
 if preset:
  assert k==preset and not actions and not obs and not values and not gate
  return []
 if '_' in name:
  thr=bank[meta[key]['fold']]['cost']['32K']['q3']
  import struct
  thr=struct.unpack('f',struct.pack('f',thr))[0]
  assert gate=='O' and k in (2,3) and len(obs)==(0 if name.endswith(('_H1','_H2')) else 2) and len(values)==1 and 0<=values[0]<=1 and actions==[[2,int(values[0]>thr),k]] and k==2+int(values[0]>thr)
  return []
 ms=[1] if name=='DF0' else [2]
 assert [a[0] for a in actions]==ms and len(obs)==ms[-1] and len(values)==len(ms)
 assert gate==('O' if ms[-1]==2 else None)
 errors=[]
 for (m,go,next_k),v in zip(actions,values,strict=True):
  p,t=evaluate(bank,key,meta,m,obs[:m])
  assert abs(v-p)<5e-5 and go==int(p>t)==int(v>t) and next_k==m+go,(key,name,m,p,t,v,actions)
  if m<ms[-1]:assert go
  errors.append(abs(p-v))
 assert actions[-1][-1]==k
 return errors
def unpack(log,actions):
 if not actions:return [],[]
 return [row[0] for row in log[:actions[-1][0]]],[log[m-1][5] for m,_,_ in actions]
