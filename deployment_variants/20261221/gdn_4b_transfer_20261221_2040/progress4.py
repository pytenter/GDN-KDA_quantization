from jobs4 import *
import math
for i in [0,1]:
 for which,ar,spec in [('scan','p1ar','p1n'),('confirm','confirmAR','confirmSpec')]:
  rs={}
  for f in sorted(Path(f'out/{spec}{i}/requests').glob('*.json')):
   a=rd(f);k=a['key'];m=a['method'];g=Q[k]['band']
   r=Path(f'out/{ar}{i}/requests/early:{g}:{k}:ar:0.json')
   if r.exists():
    ref=rd(r);assert a['ids']==ref['ids'] and a['finish']==ref['finish'],(i,k,m)
   rs.setdefault(k,{})[m]=a['decode_tokens']/a['decode_seconds']
  if rs:
   print(i,which,sum(map(len,rs.values())),[(k,len(v),max(v,key=v.get),round(max(v.values()),2)) for k,v in rs.items()])
