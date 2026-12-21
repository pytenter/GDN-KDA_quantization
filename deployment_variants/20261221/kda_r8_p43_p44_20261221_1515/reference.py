"""Independent scalar action semantics and causal CPU reference. Traces [m,best,op,arg]."""
import numpy as np
from math4 import predict
METHODS=['Native3','Segmented3','C3','Q23','A','B','C','D','D0']
ARMS=METHODS[4:]
STEPS={'A':(),'B':(1,),'C':(2,),'D':(1,2),'D0':(1,2)}
PRIMARY=[(s,'Native3') for s in ('Q23','A','B','C','D')]+[('D',s) for s in ('B','C','D0')]
def choose_action(arm,m,values,gains):
 assert arm in STEPS and 1<=m<15 and len(values)==16-m
 k=m+max(range(len(values)),key=values.__getitem__)
 legal=[x for x in STEPS[arm] if m+x<15]
 if legal:
  b=max(legal,key=lambda x:(gains[x],-x))
  if gains[b]>0:return 'CHECK',b
 return 'LOCK',k
def decode(w,m):
 assert w>0
 k=w>>8;op=w&255
 assert m<=k<=15
 if op<=15:
  assert k==op
  return [m,k,'LOCK',k]
 assert op in (16,17) and m+op-15<15
 return [m,k,'CHECK',op-15]
def test():
 n=0
 for m in range(1,15):
  for k in range(m,16):
   val=[int(i==k) for i in range(m,16)]
   for a in STEPS:
    for g in ((0,0),(1,1),(1,2),(-1,-2)):
     op,x=choose_action(a,m,val,{1:g[0],2:g[1]})
     assert decode(256*k+(x if op=='LOCK' else 15+x),m)==[m,k,op,x]
     if op=='LOCK':assert x==k
     else:assert m+x<15 and x in STEPS[a]
     n+=1
  assert choose_action('D',m,[1]*(16-m),{1:0,2:0})==('LOCK',m)
 assert choose_action('D',2,[1]+[0]*13,{1:0,2:1})==('CHECK',2)
 assert choose_action('D',4,[1]*12,{1:-1,2:-1})==('LOCK',4)
 return n
def calibrated(p,a,d):
 x=p.clip(1e-5,1-1e-5)
 v=1/(1+np.exp(-np.clip(a*np.log(x/(1-x))+d,-45,45)))
 return np.minimum.accumulate(np.where((a==1)&(d==0),p,v),axis=-1)
def features(q,charge,m):
 scores=(1+q.cumsum(-1)-charge)[...,m-1:]
 z=np.clip(q,1e-6,1-1e-6)
 h=-(z*np.log(z)+(1-z)*np.log(1-z)).mean(-1)
 s=np.sort(scores,axis=-1);v=q[...,m-1:m+1]
 return np.concatenate((q,q*q,s[...,-1:],h[...,None],(s[...,-1]-s[...,-2])[...,None],v*(1-v)),axis=-1),scores
def route(x,base,f,band,arm,plain=False,mask=None):
 p=f['prices'][band];charge=np.array(p['charge'],'f')
 steps=[];m=1
 while True:
  q=predict(x[:m],base['heads'],m)
  if not plain:q=calibrated(q,*np.asarray(f['cal'][band][m-1],'f'))
  h,val=features(q,charge,m)
  g={}
  if arm!='A':
   mu,std,w,b=[np.asarray(v,'f') for v in f['d2'][arm][m-1]]
   gains=((h-mu)/std).clip(-12,12)@w+b
   g={1:gains[0],2:gains[1]}
  op,v=choose_action(mask or arm,m,val,g);k=m+int(val.argmax())
  steps.append([m,k,op,v])
  if op=='LOCK':return v,steps
  m+=v
if __name__=='__main__':print('CPU actions',test())

