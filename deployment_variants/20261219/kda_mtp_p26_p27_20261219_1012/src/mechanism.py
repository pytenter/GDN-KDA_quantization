"""Compute prompt-balanced component contrasts and the holdout confirmation."""
from tables import *
from online_stats import bootstrap
def run():
 raw=[r for r in load('micro_raw.csv') if r['stage'] in ('fit','check') and r['k']=='3']
 out=[]; contrasts=[]
 for stage in ['fit','check','all']:
  x=[r for r in raw if stage=='all' or r['stage']==stage]
  for s in [0,8,16,32]:
   y=[r for r in x if int(r['s'])==s]
   def metrics(v):
    e=[a for a in v if a['kind']=='event'];w=[a for a in v if a['kind']=='wall']
    assert len(w)==len(e) and len(e)>0
    cols=['proposal_ms','target_ms','accept_ms','commit_ms','extend_ms','whole_ms','model_ms','body_ms','mlp_ms','write_ms','mla_ms','attention_ms']
    if s:cols+=['scan_ms','merge_ms']
    d={k:np.mean([float(a[k]) for a in e]) for k in cols}
    d.update(wall_ms=np.mean([float(a['wall_ns'])/1e6 for a in w]),points=len(e))
    d['projection_etc_ms']=d['attention_ms']-d['write_ms']-d['mla_ms']
    d['head_etc_ms']=d['model_ms']-d['body_ms']
    return d
   m={}
   for l in ['8K','32K']:
    v=[z for z in y if z['cell'].startswith(l+'-')]
    m[l]=metrics(v)
    out.append(dict(stage=stage,s=s,length=l,**m[l]))
   diff={k:m['32K'][k]-m['8K'][k] for k in m['32K'] if k!='points'}
   contrasts.append(dict(stage=stage,s=s,**diff,mla_share=diff['mla_ms']/diff['whole_ms']))
 write('T2_components.csv',out);write('T2_increments.csv',contrasts)
if __name__=='__main__':run()
