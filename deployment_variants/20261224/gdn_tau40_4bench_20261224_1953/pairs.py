"""Transient check of completed subjects only. No writes to the experiment."""
from pathlib import Path
import math,os,json,csv,collections,itertools,sys
r=Path(os.environ['RUN'])
arms=['AR','FULL40','STATIC40','NOLOCK40','NOEXT40']
def read(p):return json.loads(p.read_bytes())
def agg(z):return sum(x[0]for x in z)/sum(x[1]for x in z)
def interval(d):
 groups=collections.defaultdict(dict);plan=list(csv.DictReader((d/'jobs.csv').open()))
 for j in plan:
  m,g,arm,u,t=j['model'],j['gpu'],j['arm'],j['unit'],j['turn']
  key=u+'-t'+t if j['scope']=='short' else u;band='speed32' if j['dataset']=='32K' else 'speed8'
  out=d/'deploy'/m/'out'/('run'+j['stage']+g)
  p=out/'requests'/('early:'+band+':'+key+':'+j['method']+':0.json')
  if p.is_file():
   x=read(p);assert x['assignment']==j
   a=groups[m,j['dataset'],g,u,t];a[arm]=x
   assert all(x[k]==a['AR'][k]for k in ('input_sha256','input_tokens','history_sha256','ids','finish'))
   if t=='2':assert x['history_sha256']==groups[m,j['dataset'],g,u,'1']['AR']['output_sha256']
   if arm=='STATIC40':assert x['proposed']==5*x['rounds']
 print('fresh',sum(len(s)for s in groups.values()),'paired to AR',sum(len(s)-1 for s in groups.values()))
 for m in ['9B','4B']:
  for ds in ['MT','GSM','HE','8K','32K']:
   bycard=[];size=[]
   for card in ['0','1']:
    base=[(u,t)for (mo,b,g,u,t),a in groups.items() if (mo,b,g)==(m,ds,card) and len(a)==5]
    if ds=='MT':base=[(u,t)for u,t in base if (u,'2'if t=='1' else '1')in base]
    if not base:break
    size.append(len(base)//(2 if ds=='MT' else 1));data=[]
    for arm in arms:
     z=[groups[m,ds,card,u,t][arm] for u,t in base];data.append((sum(x['decode_tokens']for x in z),sum(x['decode_seconds']for x in z)))
    bycard.append(data)
   if len(bycard)==2:
    speed=[agg(t)for t in zip(*bycard)];diff=[100*(math.sqrt(math.prod(v[op][1]/v[1][1] for v in bycard))-1)for op in (2,3)]
    print(m,ds,size,'tps AR FULL STATIC NOLOCK NOEXT',*[round(x,3)for x in speed],'effects %',*[round(x,3)for x in diff])
if __name__=='__main__':interval(r/(r.name+'_'+sys.argv[1]))
