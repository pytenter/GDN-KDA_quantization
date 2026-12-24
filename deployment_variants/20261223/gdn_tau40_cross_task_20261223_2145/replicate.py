"""Compare fresh rerun with original. Single pass per round, never treat repeats as independent prompts."""
import sys,csv,json,math,hashlib
from pathlib import Path
from statistics import median
from collections import Counter
A,B,O=map(Path,sys.argv[1:4]);O.mkdir(exist_ok=True)
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,x):
 with (O/p).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def index(base):
 r=[x for i in [0,1]for x in rows(base/f'gpu{i}.csv')]
 assert len(r)==len(set(x['job_id']for x in r))==2880 and len(set(x['raw_sha']for x in r))==2880
 return {x['job_id']:x for x in r}
a,b=index(A),index(B)
assert a.keys()==b.keys() and not ({x['raw_sha'] for x in a.values()} & {x['raw_sha']for x in b.values()})
flags=['input_sha256','output_sha256','history_sha256','input_tokens','output_tokens','stop','rounds','decisions','proposed','accepted','depth_hist','one_more']
parts=[]
for j,x in a.items():
 y=b[j]
 assert x['run_id']!=y['run_id'] and x['protocol']!=y['protocol']
 assert all(x[k]==y[k]for k in ['model','dataset','gpu','unit','turn','slot','method','fold','card_sequence','max_new_tokens'])
 assert x['ids_equal']==y['ids_equal']=='1' and x['first_tokens']==y['first_tokens']=='1'
 mismatch=[k for k in flags if x[k]!=y[k]]
 parts.append(dict(job_id=j,model=x['model'],dataset=x['dataset'],gpu=x['gpu'],unit=x['unit'],turn=x['turn'],method=x['method'],differences=' '.join(mismatch),first_s=x['decode_seconds'],second_s=y['decode_seconds'],shift_pct=100*(float(y['decode_seconds'])/float(x['decode_seconds'])-1)))
write('paired_requests.csv',parts)
def stats(v,fn,key):return {tuple(r[k]for k in key.split()):r for r in rows(v/'stats'/fn)}
first,second=[stats(f,'effects.csv','model dataset metric baseline')for f in [A,B]]
rates=[stats(f,'rates.csv','model dataset arm')for f in [A,B]]
folds=[stats(f,'folds.csv','model dataset fold')for f in [A,B]]
result=[]
for k,row in first.items():
 m,d,metric,base=k
 y=second[k];out=dict(model=m,dataset=d,metric=metric,baseline=base)
 for num,r in enumerate([row,y]):
  tag=['first','repeat'][num]
  for f in ['gain_pct','lo95','hi95','gpu0_pct','gpu1_pct','wins','losses']:out[tag+'_'+f]=r[f]
  for name,method in [('base',base),('tau','linearTau11')]:out[tag+'_'+name+'_tps']=rates[num][m,d,method][metric+'_tps']
  out[tag+'_folds']=' '.join(folds[num][m,d,str(i)]['k']for i in range(4))
 out['change_pp']=float(y['gain_pct'])-float(row['gain_pct'])
 out['sign_flip']=int(float(y['gain_pct'])*float(row['gain_pct'])<0)
 result.append(out)
write('effects_both.csv',result)
import gzip
def actions(root):
 r={}
 with gzip.open(root/'rounds.csv.gz','rt') as f:
  for x in csv.DictReader(f):
   fields='round before after k accepted width decisions actions graph draft_steps one_more'.split()
   r.setdefault(x['job_id'],hashlib.sha256()).update(('|'.join(x[k]for k in fields)+'\n').encode())
 return {k:v.hexdigest() for k,v in r.items()}
aa,bb=map(actions,(A,B))
diff=[k for k in sorted(aa.keys()|bb.keys()) if aa.get(k)!=bb.get(k)]
note=dict(total_pairs=len(parts),fresh_receipts=5760,changed=Counter(k for r in parts for k in r['differences'].split()),round_traces_compared=len(aa.keys()|bb.keys()),round_trace_differences=diff,repeat_fold_changes=sum(folds[0][k]['k']!=folds[1][k]['k']for k in folds[0]),notes='Both runs kept separately. No extra independent subjects. No pooling of repeated runs.')
(O/'replication.json').write_text(json.dumps(note,indent=2)+'\n')
print(json.dumps(note)[:500])
