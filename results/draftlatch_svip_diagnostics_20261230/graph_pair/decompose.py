import csv, math, sys, collections
from pathlib import Path
base=Path(__file__).resolve().parent
def read(name):return list(csv.DictReader((base/name).open()))
def write(file,data):
 with (base/file).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
old=read('main_rates.csv');t=read('same_inputs.csv');q=read('metrics.csv')
def get(v,k):return float(v[k])
def ratio(a,b,k):return get(a,k)/get(b,k)
def pct(x):return (x-1)*100
terms=[]
for m in ['9B','4B']:
 def at(b,a):return next(v for v in old if v['model']==m and v['batch']==b and v['arm']==a)
 def scale(b,k):return ratio(at(b,'DL'),at(b,'SVIP'),k)
 d,e=[scale(b,'delivery') for b in ['old','new']]
 c,h=[scale(b,'ms') for b in ['old','new']]
 u=50*(e-d)*(1/c+1/h);v=50*(d+e)*(1/h-1/c)
 assert abs(u+v-100*(e/h-d/c))<1e-9
 terms.append(dict(model=m,old_gain=pct(d/c),new_gain=pct(e/h),delivery_change_pp=u,time_change_pp=v,round_time_fraction_pct=100*v/(u+v)))
 for scope in (['six','expanded14'] if m=='9B' else ['six']):
  cells=[x for x in t if x['model']==m and (x['paired_six']=='True' or scope=='expanded14')]
  arms=['Kold','Vold','K14','S14','V14']+(['K105','S105','V105'] if scope=='six' else [])
  vals={}
  for a in arms:
   r=[x for x in cells if x['arm']==a]
   assert len(r)==(224 if scope!='six' else 52 if m=='9B' else 12)
   vals[a]=[]
   for task in ['MT','GSM','HE','8K','32K']:
    rows=[x for x in r if x['task']==task]
    s=lambda name:sum(get(x,name) for x in rows)
    vals[a].append((s('decode')/s('sec'),s('decode')/s('rounds'),1e3*s('sec')/s('rounds')))
   z=next(x for x in q if x['model']==m and x['task']=='macro' and x['arm']==a and x['scope']==scope)
   for i,k in enumerate(['tps','delivery','ms']):
    v=vals[a]; number=math.prod(x[i] for x in v[:3])**.25*(v[3][i]*v[4][i])**.125
    assert math.isclose(number,get(z,k),rel_tol=1e-10)
  print('PASS',m,scope)
write('decomposition.csv',terms)
print(terms)
