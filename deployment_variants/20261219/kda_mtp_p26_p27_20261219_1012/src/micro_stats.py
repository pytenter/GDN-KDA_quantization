from tables import *
from online_stats import bootstrap
def run():
 a=load('micro_raw.csv');checks=load('micro_checks.csv');summ=[];st=[];ratios=[]
 for (stage,s),v in sorted(by(checks,lambda x:(x['stage'],x['s'])).items()):
  summ.append(dict(stage=stage,s=s,checks=len(v),prompts=len(set(r['key'] for r in v)),k=sorted(set(map(lambda r:int(r['k']),v))),N=sorted(set(int(r['N']) for r in v)),full_scores=sum(int(r['identical_target']) for r in v),same_top=sum(int(r['next_top1']) for r in v),same_logits=sum(int(r['next_logits']) for r in v),chain=sum(int(r['proposed_chain']) for r in v),max_ties=max(int(r['ties_max']) for r in v),max_abs=max(float(r['max_abs']) for r in v),max_rel=max(float(r['rel_l2']) for r in v),max_lse=max([float(r['lse_abs']) for r in v if r['lse_abs']] or [None])))
 for (stage,l,s,k),v in sorted(by(a,lambda x:(x['stage'],x['cell'].split('-')[0],int(x['s']),int(x['k']))).items()):
  d=dict(stage=stage,length=l,s=s,k=k,snapshots=len(set(r['snapshot'] for r in v)))
  ev=[r for r in v if r['kind']=='event'];wall=[float(r['wall_ns'])*1e-6 for r in v if r['kind']=='wall']
  assert len(ev)==len(wall)
  d.update(n=len(ev),wall_ms=np.mean(wall),median_wall_ms=np.median(wall))
  for m in ev[0]:
   if m.endswith('_ms') and ev[0][m]:d[m]=np.mean([float(r[m]) for r in ev])
  d['other_extend_ms']=d['extend_ms']-d['mla_ms']-d.get('mlp_ms',0)-d.get('write_ms',0)
  st.append(d)
 for stage in ('fit','check'):
  for l in ('8K','32K'):
   g=[r for r in a if r['stage']==stage and r['cell'].startswith(l+'-') and int(r['k'])==3]
   if not g:continue
   for s in [8,16,32]:
    for metric in ('wall_ns','mla_ms','extend_ms','whole_ms'):
     subset=[r for r in g if r['kind']==('wall' if metric=='wall_ns' else 'event')]
     per=by(subset,lambda r:(r['key'],r['anchor'],r['rep']))
     pts=defaultdict(list);cells={}
     for (q,u,r),d in per.items():
      y={int(i['s']):float(i[metric]) for i in d}
      assert len(d)==len(y)==4 and len(set(i['N'] for i in d))==1
      pts[q,u].append(y[s]/y[0]);cells[q]=d[0]['cell']
     assert all(len(d)==21 for d in pts.values())
     gq=by(list(pts),lambda t:t[0]);keys=sorted(gq)
     z=np.array([np.mean([math.log(statistics.median(pts[b])) for b in gq[q]]) for q in keys])
     w=bootstrap(keys,[cells[q] for q in keys]);lo,hi=quantile(np.exp(w@z/len(z)))
     ratios.append(dict(stage=stage,length=l,s=s,metric=metric,ratio=np.exp(z.mean()),lo=lo,hi=hi,prompts=len(keys)))
 write('T1_checks.csv',summ);write('T2_time.csv',st);write('T2_paired.csv',ratios)
if __name__=='__main__':run()
