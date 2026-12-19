"""Range is a workload scenario, NOT a confidence interval."""
import json,csv,sys,glob,math,time,statistics,collections
from pathlib import Path
def read(p):return json.loads(Path(p).read_bytes())
def est():
 inputs={a['key']:a['group']+'_'+a['entropy'] for a in csv.DictReader(open('results/inputs.csv'))}
 plan=list(csv.DictReader(open('frozen/online.csv')))
 jobs=[(i,Path('raw')/('r'+i['repeat']+'-'+i['key']+'-'+i['method']+'.json')) for i in plan]
 mean=statistics.mean
 t=collections.defaultdict(list);length=collections.defaultdict(list);sec=collections.defaultdict(list)
 doc={};left=[];chart=[]
 for label,p in jobs:
  if not p.with_suffix('.sha').exists():left.append(label);continue
  x=read(p);key=label['key'];m=label['method'];block=label['block'];g=inputs[key]
  if block=='B':block='A1'
  doc[block,key]=x['n']
  if label['block']!='B':length[block,g].append(x['n'])
  sec[m,g].append(x['total_ns']/1e9)
  chart.append((x['ts'],label['block'],x['total_ns']/1e9))
  if x['decode_n']>=256:t[m,g].append((x['decode_ns']/x['decode_n']/1e9,x['ttft_ns']/1e9))
 for process,b in [('a0-q01','A0'),('a1-q01','A1'),('n3-q01','N3'),('b-q01','B')]:
  for p in Path('ops',process).glob('p2:*:test*.json'):
   x=read(p);_,key,k,_=x['rid'].split(':')
   if not k.isdigit() or x['n']<80:continue
   g=inputs[key];m=b if b!='B' else 'B%02d'%int(k)
   if not t[m,g]:t[m,g].append((x['decode_ns']/x['decode_n']/1e9,x['ttft_ns']/1e9))
 def estimate(b,key,m,scenario):
  g=inputs[key];L=length[b,g] or length['A1',g] or length['A0',g] or [2048]
  n=doc.get((b,key),None)
  if n is None:
   if scenario==1:n=mean(L)
   if scenario==0:n=max(64,mean(L)*.65)
   if scenario==2:n=min(4096,mean(L)*1.25+1000)
  a=t[m,g] or t[m,g.split('_')[0]+'_high']
  if not a:return 30
  return (statistics.median(v[1] for v in a)+n*statistics.median(v[0] for v in a))*[.94,1.0,1.14][scenario]
 scenarios=[]
 for s in (0,1,2):
  groups=collections.Counter();extra=0
  for j,x in enumerate(left):
   b=x['block'];key=x['key'];m=x['method']
   groups[b]+=estimate('A1' if b=='B' else b,key,m,s)
   if j and left[j-1]['block']!=b:extra+=75 if b=='B' else 44
  fork=0
  for key in inputs:
   if not list(Path('ops').glob('*/'+key+'.validated.json')):
    fork+=estimate('A1',key,'B03',s)+[11,17,35][s]
  total=sum(groups.values())+extra+fork+300
  scenarios.append(dict(natural_s=round(sum(groups.values())),B_h=round(groups['B']/3600,2),other_h=round((sum(groups.values())-groups['B'])/3600,2),starts_s=extra,rebuild_and_diagnostics_s=round(fork)+300,total_h=round(total/3600,2),eta=time.strftime('%Y-%m-%d %H:%M',time.localtime(time.time()+total))))
 print(json.dumps(dict(count=len(chart),measured_seconds=sum(x[2] for x in chart),scenarios=scenarios)))
if __name__=='__main__':est()
