"""Order and anchor selection fixed before any timing on Ling."""
import csv,json,sys,math,hashlib
from pathlib import Path
from collections import Counter
ORDER=['ar old new','new ar old','old new ar','ar new old']
ARMS={'ar':['A1'],'old':['O02','O03'],'new':['B01','B02','B03','B04','B05']}
OFF=[0,32,64,128,256,512,1024,2048]
def rows(p):return list(csv.DictReader(open(p)))
def rot(x,n):i=n%len(x);return x[i:]+x[:i]
def panel(p):
 a=rows(p); assert len(set(x['key'] for x in a))==len(a)==32
 assert Counter((x['fold'],x['group'],x['entropy']) for x in a)==Counter({(str(i),g,e):2 for i in range(4) for g in ['speed8','speed32'] for e in ['low','high']})
 return sorted(a,key=lambda x:(int(x['order']),x['group'],x['entropy']))
def plan(a):
 pre=[]
 for f,order in enumerate(ORDER):
  qs=[x for x in a if int(x['fold'])==f]
  for j,route in enumerate(order.split()):
   for i,q in enumerate(rot(qs,2*j)):
    for arm in rot(ARMS[route],8*f+i):
     k=0 if arm=='A1' else int(arm[1:])
     pre.append(dict(key=q['key'],fold=f,block='B' if k else 'A1',route=route,arm=arm,method=f'B{k:02d}' if k else 'A1',k=k))
 out=[]
 for i,x in enumerate(pre+pre[::-1]):
  rep=1+i//256
  out.append(dict(seq=i,job_id='p27-{key}-{arm}-r'.format(**x)+str(rep),**x,repeat=rep))
 assert len(set(x['job_id'] for x in out))==512 and set(Counter(x['arm'] for x in out).values())=={64}
 return out
def make_anchors(starts):
 assert starts==sorted(set(starts)) and len(starts)>0
 return {**{'offset'+str(v):next((s for s in starts if s>=v),None) for v in OFF},**{'oct'+str(j):starts[(2*j+1)*len(starts)//16] for j in range(8)}}
def select(a,old):
 z={}
 for r in a:
  if any(all(r[n]==v[n] for n in ['group','entropy','fold']) for v in z.values()):continue
  key=r['key'];p=old/(f'r1-{key}-B03.json')
  doc=json.loads(p.read_bytes());rounds=doc['trace']['rounds']
  turns=sorted(set((len(rounds)*u)//4 for u in (1,3)))
  z[key]={**{k:r[k] for k in ('group','entropy','order','fold')},'turns':turns,'source':hashlib.sha256(p.read_bytes()).hexdigest(),'starts':[rounds[i]['before'] for i in turns],'N':[rounds[i]['N'] for i in turns],'n':doc['n']}
 assert len(z)==16
 return z
if __name__=='__main__':
 a=panel('frozen/panel.csv');q=plan(a)
 assert len(set(make_anchors([1,2,4]).values()))==4
 assert all(x['key']==y['key'] and x['arm']==y['arm'] for x,y in zip(q,q[::-1]))
 if sys.argv[1]=='plan':
  with open('frozen/online.csv','x') as f:
   w=csv.DictWriter(f,fieldnames=q[0]);w.writeheader();w.writerows(q)
  m=select(a,Path(sys.argv[2]))
  Path('frozen/micro.json').write_text(json.dumps(m,indent=2))
  print('preselection',len(m),Counter(n for x in m.values() for n in x['N']))
 elif sys.argv[1]=='check':
  by={r['job_id']:r for r in rows(sys.argv[2])}
  assert len(by)==len(rows(sys.argv[2]))==512
  for x in q:
   for n,v in x.items():assert by[x['job_id']][n]==str(v)
 print('plan OK',len(q))
