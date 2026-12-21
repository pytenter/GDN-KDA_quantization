"""Aggregate sealed, de-identified chains. Only the topic is a sampling unit."""
import sys,csv,math,statistics,json,hashlib
from pathlib import Path
import numpy as np
from collections import Counter
base=Path(__file__).resolve().parent
def load(f):
 with open(f,encoding='utf-8-sig',newline='') as s:return list(csv.DictReader(s))
def save(f,x):
 with open(f,'w',newline='') as s:
  w=csv.DictWriter(s,list(x[0]),lineterminator='\n');w.writeheader();w.writerows(x)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def atlas(folder):
 raw=load(folder/'chains.csv');meta=json.loads((folder/'manifest.json').read_text())
 panel=load(base/'fixed/panel.csv')
 assert digest(base/'fixed/panel.csv')==meta['panel_sha']
 assert len(panel)==246 and len(raw)==984
 ids={(r['key'],int(r['anchor']),r['prefix_sha']):r['cell'] for r in panel}
 assert len(ids)==246 and len(set(i[-1] for i in ids))==246
 qs='ABCD'
 for head in qs:
  group=[r for r in raw if r['q']==head]
  assert len(group)==246 and {(r['key'],int(r['anchor']),r['prefix_sha']):r['cell'] for r in group}==ids
  for r in group:
   x=int(r['L15'])
   assert 0<=x<=15 and int(r['right_censored'])==int(x==15)
   assert r['head_sha']==meta['heads'][head]['sha'] and r['revision']==meta['heads'][head]['revision']
   assert all(len(r[k])==64 for k in ('config_sha','head_sha','receipt','sha'))
   assert int(r['gpu_verified'])==(head!='D')
 old={r['prefix_sha']:r for r in load(base/'fixed/labels.csv') if r['k']=='15' and r['strict']==r['oct']=='1'}
 for r in raw:
  if r['q']=='A':
   v=old[r['prefix_sha']]
   assert int(v['L'])==int(r['L15']) and v['candidate_sha']==r['sha']
 t1=[];t2=[];t3=[];t4=[];sens=[];topic=[];capture=json.loads((folder/'feature_capture.json').read_text())
 rng=np.random.default_rng(446)
 for g,n,nq in [('8K',127,16),('32K',119,15)]:
  keys=[i for i in sorted(ids) if ids[i].startswith(g+'-')]
  prompts=sorted({i[0] for i in keys});assert len(keys)==n and len(prompts)==nq
  counts=np.array([sum(i[0]==k for i in keys) for k in prompts])
  category={k:next(ids[i] for i in keys if i[0]==k).split('-')[1] for k in prompts}
  samples=[]
  for cell in ('low','high'):
   take=[j for j,k in enumerate(prompts) if category[k]==cell]
   samples.append(rng.choice(take,size=(10000,len(take)),replace=True))
  idx=np.concatenate(samples,axis=1)
  vals={};avg={};boot={}
  for q in qs:
   sub=[r for r in raw if r['q']==q and r['cell'].startswith(g+'-')]
   d={r['prefix_sha']:r for r in sub}
   values=vals[q]=np.array([int(d[i[2]]['L15']) for i in keys])
   totals=np.array([sum(x for i,x in zip(keys,values) if i[0]==k) for k in prompts])
   avg[q]=totals/counts
   for k,a,c in zip(prompts,totals,counts):topic.append(dict(length=g,q=q,key=k,entropy=category[k],anchors=c,sum_L15=a,mean_L15=a/c))
   boot[q]=totals[idx].sum(1)/counts[idx].sum(1)
   lo,hi=np.quantile(boot[q],[.025,.975])
   r=dict(length=g,q=q,questions=nq,anchors=n)
   other=r.copy();acc=0;prior=n
   for j in range(1,16):
    cnt=int((values>=j).sum())
    acc+=cnt
    trunc=np.minimum(values,j)
    assert int(trunc.sum())==acc
    r['L'+str(j)]=trunc.mean()
    other['L'+str(j)]=np.mean([np.mean([a for i,a in zip(keys,trunc) if i[0]==k]) for k in prompts])
    t2.append(dict(length=g,q=q,position=j,survive_num=cnt,survive_den=n,survival=cnt/n,conditional_num=cnt,conditional_den=prior,conditional=cnt/prior if prior else 'NA'))
    prior=cnt
   t1.append(dict(**r,median_L15=np.median(values),right_censored=prior,right_rate=prior/n,lo95=lo,hi95=hi,point4=int(r['L15']>=4),point5=int(r['L15']>=5),lower4=int(lo>=4),lower5=int(lo>=5)))
   sens.append(other)
   if q!='A':
    delta=values.mean()-vals['A'].mean()
    ci=np.quantile(boot[q]-boot['A'],[.025,.975,.05/12,1-.05/12])
    pd=avg[q]-avg['A']
    t3.append(dict(length=g,q=q,reference='A',questions=nq,anchors=n,delta=delta,lo95=ci[0],hi95=ci[1],lo_simultaneous=ci[2],hi_simultaneous=ci[3],wins=(pd>0).sum(),ties=(pd==0).sum(),losses=(pd<0).sum(),topic_delta=pd.mean(),largest_topic_share=max(counts)/n))
   def duration(rows,key):
    return statistics.mean([float(x[key]) for x in rows]) if rows else 'NA'
   native=q!='D'
   cold=[x for x in sub if x['prev_cached']=='0']
   hot=[x for x in sub if x['prev_cached'] and int(x['prev_cached'])>0]
   c=[x for x in capture if x['key'] in prompts]
   # The process allocator peak is cumulative, not a length-specific peak.
   t4.append(dict(length=g,q=q,anchors=n,stage_peak_GiB=max(int(x['peak_bytes']) for x in raw if x['q']==q)/2**30,scope='SGLang target + draft' if native else 'standalone DFlash + shared embedding and head',
       native_remaining14_incl_head_ms=duration(sub,'draft_ms') if native else 'NA',D_rebuild_n=len(cold) if not native else 'NA',D_rebuild_ms=duration(cold,'draft_ms'),
       D_incremental_n=len(hot) if not native else 'NA',D_incremental_ms=duration(hot,'draft_ms'),
       D_lm_head_top1_ms=duration(sub,'lm_ms') if not native else 'NA',D_crop_ms=duration(sub,'crop_ms') if not native else 'NA',
       D_feature_prefill_inclusive_per_prompt_ms=duration(c,'prefill_gpu_ms') if not native else 'NA',
       D_copy_write_hash_per_prompt_ms=duration(c,'materialize_ms') if not native else 'NA',
       D_feature_rows=sum(int(v['limit']) for v in c) if not native else 'NA',isolated_feature_hook_gpu_ms='NA'))
 for f,tab in [('T1_quality',t1),('T2_survival',t2),('T3_paired',t3),('T4_cost',t4),('prompt_equal',sens),('by_prompt',topic)]:save(folder/(f+'.csv'),tab)
 plot(t2,folder)
 for v in t1:print(v['length'],v['q'],*(f'{v[k]:.4f}' for k in ('L15','lo95','hi95')))
def plot(t,folder):
 colors=['#20385c','#cd6828','#078778','#954896']
 lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="420" viewBox="0 0 1060 420">','<rect width="1060" height="420" fill="#fff"/>','<g font-family="Arial, sans-serif" font-size="13" fill="#18334b">']
 for i,g in enumerate(['8K','32K']):
  left=60+518*i
  lines.append(f'<text x="{left}" y="32" font-size="18" font-weight="bold">{g} · P(L ≥ j)</text>')
  for z in range(6):
   y=330-54*z
   lines.append(f'<path d="M{left} {y}h434" stroke="#dce3ea"/><text x="{left-10}" y="{y+4}" text-anchor="end">{20*z}%</text>')
  for j in range(1,16):
   lines.append(f'<text x="{left+(j-1)*31}" y="351" text-anchor="middle">{j}</text>')
  for q,c in zip('ABCD',colors):
   points=[(left+(v['position']-1)*31,330-270*v['survival']) for v in t if v['q']==q and v['length']==g]
   lines.append('<polyline fill="none" stroke="'+c+'" stroke-width="2.5" points="'+' '.join(f'{x},{y:.3f}' for x,y in points)+'"/>')
   lines.extend(f'<circle cx="{x}" cy="{y:.3f}" r="3" fill="{c}"/>' for x,y in points)
 for i,(txt,c) in enumerate(zip(['A · base','B · midtrain','C · 30T','D · UBTree DFlash (single chain)'],colors)):
  left=128+i*201
  lines.append(f'<path d="M{left} 390h24" stroke="{c}" stroke-width="3"/><text x="{left+32}" y="394">{txt}</text>')
 lines.append('</g></svg>')
 (folder/'survival.svg').write_text(''.join(lines))
if __name__=='__main__':atlas(Path(sys.argv[1]))
