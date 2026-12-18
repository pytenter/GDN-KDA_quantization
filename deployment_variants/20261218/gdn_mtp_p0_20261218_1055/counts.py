"""Run after summarize.py. Counts prompts once. Approximate paired resampling by prompt, no independent GPU repeats."""
import os,sys,csv,hashlib,itertools,random,statistics,math,json,collections
from pathlib import Path
src=Path(sys.argv[1]);out=Path(sys.argv[2])
read=lambda f:json.loads((src/f).read_bytes())
for l in (src/'SHA256SUMS').read_text().splitlines():
 h,k=l.split('  ');assert hashlib.sha256((src/k).read_bytes()).hexdigest()==h
def save(f,seq):
 if not seq:return
 with (out/(f+'.csv')).open('w',newline='')as fp:
  w=csv.DictWriter(fp,list(seq[0]));w.writeheader()
  for r in seq:w.writerow({k:format(v,'.3f') if type(v)==float else v for k,v in r.items()})
names={'ar':'A1','fixed3':'B','linear11':'C','lean11':'D'}
manifest=read('manifest.json')
timing=[];fail=[];deviations=[];scale=[];spread=[];order=[];cross=[];shape=[]
for st in ('short','long','panel'):
 if not all((src/(st+str(d)+'_cost.json')).exists()for d in [0,1]):continue
 rows=[];refs={};byjob={}
 for d in range(2):
  task=st+str(d);params=manifest[task];assert params['rc']=='0' and params['device']==d
  notes=read(task+'_cost.json')
  rr=read(task+'_rows.json')
  for it in params['calls']:
   m=it['manifest'];calls=it['calls'];ar=m['suite']=='ar'
   byjob[d,it['name']]=m
   assert it['complete']['passed'] and m['ring']==32
   inv={k:sorted(set(int(z.split()[n])for z in calls if z.startswith(k+' ')))for k,n in [('P0_CLOSED',2),('P0_SHARD',1)]}
   widths=[1]if ar else list(range(2,17))
   assert all(v==widths for v in inv.values()),inv
   shape.append(dict(stage=st,device=d,task=it['name'],suite=m['suite'],count=it['complete']['requests'],gdn=inv['P0_CLOSED'],split=inv['P0_SHARD'],head=sum(' lm ' in c for c in calls),projection=sum('P0_GEMM' in c for c in calls),norm=sum('P0_NORM' in c for c in calls),gpu=m['gpu_uuid'],protocol=m['protocol']))
  for r,v in zip(rr,notes,strict=True):
   assert r['raw_sha']==v['new_source'] and r['output_tokens']==v['n']
   if r['method']!='ar':assert v['graph']==v['steps']
   refs[r['raw_sha']]=v
   rows.append(r)
   for label in ('old_cmp','vs_ar'):
    if not r[label]['exact']:
     deviations.append(dict(stage=st,device=d,key=r['key'],method=r['method'],vs=label,tokens=r['output_tokens'],**r[label]))
 if st!='panel':continue
 assert len(rows)==512 and len(refs)==512
 for m in names:
  for r in [0,1]:
   for d in [0,1]:
    ct=collections.Counter((x['band'],x['fold']) for x in rows if x['rep']==r and x['device']==d and x['method']==m)
    assert len(ct)==8 and set(ct.values())=={4},ct
 for label in ['speed8','speed32','all']:
  subset=[r for r in rows if label=='all'or r['band']==label]
  keys=sorted({r['key'] for r in subset})
  pairs={(r['key'],r['device'],names[r['method']]):r for r in subset}
  assert len(keys)==(64 if label=='all'else 32) and len(pairs)==len(keys)*8
  for m in names.values():
   allm=[s for s in subset if names[s['method']]==m]
   for r in [0,1,'both']:
    a=[x for x in allm if r=='both'or x['rep']==r]
    exact=sum(x['vs_ar']['exact'] for x in a)
    pred=sum(x['old_cmp']['exact'] for x in a)
    tc=sum(x['decode_tokens']for x in a); wall=sum(x['decode_seconds']for x in a)
    scale.append(dict(group=label,rep=r,method=m,total=len(a),match_A1=exact,match_original=pred,eos=sum(x['finish']['type']=='stop' for x in a),truncated=sum(x['finish']['type']=='length' for x in a),n_clipped=sum(x['clip']>0 for x in a),clip_tokens=sum(x['clip']for x in a),nonemitting=sum(x['unemitted']or 0 for x in a),ttft_mean=statistics.mean(x['ttft']for x in a),total_s=sum(x['seconds']for x in a),decode_tokens=tc,decode_sec=wall,tps=tc/wall))
   n=sum(pairs[q,0,m]['output_sha256']==pairs[q,1,m]['output_sha256']and pairs[q,0,m]['finish']==pairs[q,1,m]['finish'] for q in keys)
   check=[x for x in read('swapped.json') if x['key']in keys and names[x['method']]==m]
   assert n==sum(x['same_ids']and x['same_stop']for x in check)
   cross.append(dict(group=label,method=m,across_cards=n,n=len(keys),same_base_both=sum(all(pairs[q,d,m]['old_cmp']['exact']for d in (0,1)) for q in keys),match_A1_both=sum(all(pairs[q,d,m]['vs_ar']['exact']for d in (0,1))for q in keys)))
   for z in [256,1024,2048,4096]:
    a=[(t['key'],w)for t in allm for w in refs[t['raw_sha']]['windows'] if w['threshold']==z]
    if not a:continue
    tc=sum(w['decode']for k,w in a);old=sum(w['old']for k,w in a);new=sum(w['new']for k,w in a)
    timing.append(dict(group=label,method=m,threshold=z,pairs=len(a),unique_prompts=len({k for k,w in a}),matched_tokens=tc,original_tps=tc/old,p0_tps=tc/new,delta_pct=100*(old/new-1),ms_token_delta=1000*(new-old)/tc))
  for x,y in [('B','A1'),('C','B'),('D','B'),('C','A1'),('D','A1')]:
   def sums(k):
    return tuple(sum(pairs[k,d,m][a] for d in (0,1)) for m in (x,y)for a in ('decode_tokens','decode_seconds'))
   def ratio(a,b,c,d):return 100*(a*d/(c*b)-1)
   rng=random.Random(20261218)
   a=list(map(sums,keys))
   sample=lambda v:ratio(*map(sum,zip(*v)))
   b=sorted(sample(rng.choices(a,k=len(a)))for _ in range(5000))
   spread.append(dict(group=label,comparison=x+'/'+y,unique=len(keys),both_cards=2*len(keys),faster_prompts=sum(ratio(*v)>0 for v in a),gain_pct=sample(a),lower=b[124],upper=b[4874]))
for k,v in dict(matched_windows=timing,panel_audit=scale,prompt_bootstrap=spread,cross_card=cross,disagreements=deviations,capture=shape).items():save(k,v)
print(len(shape),'jobs,',len(deviations),'non-matches incl. capped diagnostics vs uncapped archive,',len(spread),'prompt resamples groups')
