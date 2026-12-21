"""Independent checks of the anonymized release. Integer sums, bootstrap by question counts."""
import sys,collections,csv,math,statistics,json,itertools,hashlib
from pathlib import Path
import numpy as np
from xml.etree.ElementTree import parse
src=Path(__file__).resolve().parent
public=src.parents[2]/'results/kda_mtp_p26_p27_20261219_1012'
anchor_data=src/'fixed' if (src/'fixed/natural.csv').is_file() else public
def records(path):return list(csv.DictReader(path.open()))
def eq(x,y):
 assert math.isclose(float(x),float(y),abs_tol=1e-11,rel_tol=1e-11),(x,y)
def check(folder):
 read=lambda f:records(folder/(f+'.csv'))
 t1=read('T1_quality');t2=read('T2_survival');t3=read('T3_paired');t4=read('T4_cost');topic=read('by_prompt');sens=read('prompt_equal')
 data=read('chains');coverage=read('coverage');trials=read('checks')
 m=json.loads((folder/'manifest.json').read_text())
 assert len(t1)==len(t4)==len(sens)==8 and len(t2)==120 and len(t3)==6 and len(data)==984 and len(topic)==124
 assert len(trials)==372 and all(r['actual']==r['fixed'] and r['kv_restore']=='True' for r in trials)
 assert len(coverage)==157 and len(set((x['q'],x['key']) for x in coverage))==157
 assert all((x['key']=='v3-speed32-096')==(int(x['valid'])==0) for x in coverage)
 hist={x['key']:x for x in records(anchor_data/'natural.csv') if x['arm']=='A1' and x['repeat']=='1'}
 assert len(hist)==32
 for x in coverage:
  y=hist[x['key']]
  for a,b in [('input_sha','input_sha'),('a1_sha','output_sha'),('end','end'),('n_in','n_in'),('n_out','n')]:assert x[a]==y[b]
 expected={(x['key'],int(x['anchor']),x['prefix_sha']):x for x in records(anchor_data/'labels.csv') if x['k']=='15' and x['oct']=='1' and x['strict']=='1'}
 by=collections.defaultdict(dict)
 for row in data:
  tag=(row['key'],int(row['anchor']),row['prefix_sha'])
  assert tag in expected and row['q'] not in by[tag]
  assert int(row['context'])==int(hist[row['key']]['n_in'])+tag[1]-1
  by[tag][row['q']]=int(row['L15'])
  if row['q']=='A':assert expected[tag]['candidate_sha']==row['sha'] and expected[tag]['L']==row['L15']
 assert set(expected)==set(by) and all(set(x)==set('ABCD') for x in by.values())
 gen=np.random.Generator(np.random.PCG64(446))
 for band in ['8K','32K']:
  pair={k:v for k,v in by.items() if expected[k]['cell'].split('-')[0]==band}
  questions=sorted({i[0] for i in pair})
  n=len(pair)
  assert (n,len(questions))=={'8K':(127,16),'32K':(119,15)}[band]
  draws=np.zeros((10000,len(questions)),dtype=np.int32)
  for part in ['low','high']:
   sub=[i for i,k in enumerate(questions) if hist[k]['cell']==band+'-'+part]
   draw=gen.integers(0,len(sub),size=(10000,len(sub)))
   for i,k in enumerate(sub):draws[:,k]=(draw==i).sum(1)
  scores={}
  for name in 'ABCD':
   find=lambda tab:next(x for x in tab if x['length']==band and x['q']==name)
   full=find(t1);s=find(sens);prof=find(t4)
   a=[v[name] for v in pair.values()]
   gs=[[v[name] for k,v in pair.items() if k[0]==q] for q in questions]
   sums=list(map(sum,gs));nq=list(map(len,gs));est=draws@np.array(sums)/(draws@np.array(nq))
   scores[name]=est
   eq(full['median_L15'],statistics.median(a))
   eq(full['right_rate'],a.count(15)/len(a))
   eq(full['lo95'],np.percentile(est,2.5));eq(full['hi95'],np.percentile(est,97.5))
   for j in range(1,16):
    r=find([x for x in t2 if int(x['position'])==j])
    numer=sum(z>=j for z in a)
    denom=sum(z>=j-1 for z in a)
    eq(r['survive_num'],numer);eq(r['survive_den'],n);eq(r['survival'],numer/n)
    if denom:eq(r['conditional'],numer/denom)
    else:assert r['conditional']=='NA'
    eq(full['L'+str(j)],statistics.mean(min(v,j) for v in a))
    eq(s['L'+str(j)],statistics.mean(statistics.mean(min(v,j) for v in group) for group in gs))
   rows=[r for r in data if r['q']==name]
   eq(prof['stage_peak_GiB'],max(int(x['peak_bytes']) for x in rows)/2**30)
   perband=[x for x in rows if x['cell'].startswith(band+'-')]
   if name=='D':
    eq(prof['D_lm_head_top1_ms'],statistics.mean(float(x['lm_ms']) for x in perband))
    for cold in (0,1):
     srows=[float(x['draft_ms']) for x in perband if int(int(x['prev_cached'])==0)==cold]
     if srows:eq(prof['D_rebuild_ms' if cold else 'D_incremental_ms'],statistics.mean(srows))
   else:eq(prof['native_remaining14_incl_head_ms'],statistics.mean(float(x['draft_ms']) for x in perband))
   if name=='A':base_sums=sums;continue
   item=find(t3);diff=est-scores['A']
   eq(item['delta'],(sum(sums)-sum(base_sums))/n)
   for k,p in [('lo95',2.5),('hi95',97.5),('lo_simultaneous',5/12),('hi_simultaneous',100-5/12)]:eq(item[k],np.percentile(diff,p))
   eq(item['wins'],sum(i>j for i,j in zip(sums,base_sums)))
   eq(item['ties'],sum(i==j for i,j in zip(sums,base_sums)))
   eq(item['losses'],sum(i<j for i,j in zip(sums,base_sums)))
 parse(folder/'survival.svg')
 print('OK: 984 chains / 246 prefixes / 31 prompts, 32 A1 outputs, 372 multi-depth checks, 10000 bootstrap draws per length')
if __name__=='__main__':check(Path(sys.argv[1]))
