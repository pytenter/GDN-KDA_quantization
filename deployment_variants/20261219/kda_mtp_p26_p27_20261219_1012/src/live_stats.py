"""Read only atomic, signed receipts and use same-prompt comparisons, no extrapolation."""
from pathlib import Path
import hashlib,json,sys,csv,os,collections,statistics
from queuecheck import valid,lockid
def read(p):return json.loads(Path(p).read_bytes())
def live():
 jobs=list(csv.DictReader(open('frozen/online.csv')))
 sig=read('frozen/gate.json')['signature']
 assert sig==lockid()
 m={x['key']:x for x in csv.DictReader(open('results/inputs.csv'))}
 a={}
 for j in jobs:
  p=Path('raw')/('r'+j['repeat']+'-'+j['key']+'-'+j['arm']+'.json')
  if not valid(j,sig):continue
  x=read(p)
  a.setdefault(j['arm'],{})[j['key'],j['repeat']]=x
 print('verified',sum(map(len,a.values())),{k:len(v) for k,v in a.items()})
 def rate(rs,metric='decode'):
  return sum(r['decode_n' if metric=='decode' else 'n'] for r in rs)*1e9/sum(r['decode_ns' if metric=='decode' else 'total_ns'] for r in rs)
 for l in ('speed8','speed32'):
  print(l)
  for arm in sorted(a):
   v=[y for (q,_),y in a[arm].items() if m[q]['group']==l]
   if v:print(arm,len(v),round(rate(v),3),sum(r['decode_n'] for r in v),round(rate(v,'total'),3))
  for arms in [('A1','O02','B02'),('A1','O03','B03'),('A1','B01','B02','B03','B04','B05')]:
   match=[q for q in set.intersection(*[set(a.get(b,{})) for b in arms]) if m[q[0]]['group']==l]
   if not match:continue
   assert all(all(a['A1'][q]['ids']==a[b][q]['ids'] and a['A1'][q]['finish']==a[b][q]['finish'] for b in arms) for q in match)
   print('matched',list(arms),len(match),len({q[0] for q in match}))
   for t in ('decode','total'):
    rates=[rate([a[b][q] for q in match],t) for b in arms]
    print(t,[round(v,3) for v in rates], 'vsAR',[round(100*(v/rates[0]-1),2) for v in rates[1:]], 'new/old %',round((rates[-1]/rates[1]-1)*100,2) if len(arms)==3 else '')
   if len(arms)==3:
    for q in sorted(match)[:5]:print(q,a['A1'][q]['n'],[round(rate([a[b][q]]),2) for b in arms])
if __name__=='__main__':live()
