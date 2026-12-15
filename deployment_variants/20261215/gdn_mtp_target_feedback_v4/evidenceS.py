"""Do not read any unsealed output. Build per-question stability evidence and system-cost appendix."""
from pathlib import Path
import json,sys
import pandas as pd
import numpy as np
def make(scope):
    base=Path('report')/scope
    raw=pd.read_csv(base/'requests.csv')
    audit=json.loads((base/'audit.json').read_text())
    assert len(raw)==audit['requests']==audit['unique']
    ind=['key','device','repeat','input_sha256']
    assert not raw.duplicated(ind+['method']).any()
    selected=json.loads(Path('fit/freeze.json').read_text())
    expt=['v4history','v4draft',selected['best_nonregret'],'v4regret']
    anchors=['v3','v4history','svip-opt','dloop','dloop-full','static','v4draft',selected['best_nonregret']]
    diffs=[];bounds=[];qq=[]
    for g,df in raw.groupby('group'):
        for method in expt:
            for anchor in anchors:
                if method==anchor or anchor not in df.method.values:continue
                pair=df[df.method==method].merge(df[df.method==anchor],on=ind,validate='one_to_one',suffixes=('','_ref'))
                assert len(pair)==audit['prompts'][g]*audit['reps']
                equal=pair.output_sha256==pair.output_sha256_ref
                assert np.array_equal(pair.gpu_uuid,pair.gpu_uuid_ref)
                core=dict(group=g,method=method,base=anchor)
                if anchor in ['v3',selected['best_nonregret']]:
                    for z in pair.itertuples():
                        p,q=None,None
                        eq=z.output_sha256==z.output_sha256_ref
                        if not eq:
                            x=json.loads(Path(z.file).read_text())['ids'];y=json.loads(Path(z.file_ref).read_text())['ids']
                            j=next((i for i in range(min(len(x),len(y))) if x[i]!=y[i]),min(len(x),len(y)))
                            p=x[j:j+1];q=y[j:j+1]
                        diffs.append(dict(**core,key=z.key,repeat=z.repeat,gpu=z.device,equal=eq,first=None if eq else j+1,token=p,reference=q,length=z.output_tokens,other_length=z.output_tokens_ref))
                cols=['decode_tokens','decode_seconds','decode_tokens_ref','decode_seconds_ref']
                z=pair.groupby('key')[cols].sum()
                def gain(x):return 100*(x[...,0]*x[...,3]/(x[...,2]*x[...,1])-1)
                t=z.to_numpy()
                by_num=t[:,0]/t[:,1]
                for key,x in zip(z.index,t):
                    qq.append(dict(**core,key=key,delta_pct=gain(x),candidate=x[0]/x[1],reference=x[2]/x[3],decode_tokens=int(x[0]),reference_tokens=int(x[2])))
                omitted=gain(t.sum(axis=0)-t)
                bounds.append(dict(**core,prompts=len(t),pairs=len(pair),same=int(equal.sum()),same_questions=pair.loc[equal,'key'].nunique(),delta_pct=gain(t.sum(axis=0)),wins=int((gain(t)>0).sum()),median=np.median(gain(t)),omit_min=omitted.min(),omit_max=omitted.max(),avg_output_change=pair.output_tokens.mean()-pair.output_tokens_ref.mean(),largest_share=by_num.size and t[:,0].max()/t[:,0].sum()))
    for fname,lst in [('forks-v3-and-feedback',diffs),('sensitivity',bounds),('per-prompt',qq)]:
        pd.DataFrame(lst).to_csv(base/(fname+'.csv'),index=False)
    print(scope,'pairs',len(bounds),'fork comparisons',len(diffs))
def costs():
    root=Path('report/selection')
    timeline=pd.read_csv(root/'T8-stages.csv')
    q=timeline[timeline.tag.str.startswith('checkfinalS')]
    z=q.groupby(['tag','card','method','mode','group','round','component']).gpu_us.sum().unstack('component').reset_index()
    rows=[]
    for (g,m,c),p in z.groupby(['group','method','card']):
        for col in ['target_verify','draft_total','draft_extend','predict','feature','post_verify_feedback']:
            y=p[col].fillna(0) if col in p else None
            if y is None:continue
            rows.append(dict(group=g,method=m,card=c,component=col,unit='GPU us/round',mean=y.mean(),median=y.median(),p95=y.quantile(.95),n=len(y)))
    pd.DataFrame(rows).to_csv(root/'T8-per-round.csv',index=False)
    cost=pd.read_csv(root/'T8-micro.csv')
    a=cost[cost.tag.str.startswith('checkfinalS')]
    a=a[a.name.isin(['native_feedback','native_decision'])]
    s=a.groupby(['mode','name']).wall_us.agg(['count','mean','median',lambda v:v.quantile(.95)])
    s.columns=['n','mean_us','median_us','p95_us'];s.to_csv(root/'T8-wall.csv')
    print(s.round(3))
    all_families=pd.read_csv(root/'T2.csv')
    heads=pd.read_csv(root/'T8-heads.csv')
    cols=['parameters','gpu_us','host_us']
    median=heads.groupby('name')[cols].median().reset_index().rename(columns={'name':'model','gpu_us':'head_only_gpu_us','host_us':'head_only_wall_us'})
    joined=all_families.merge(median,on='model',validate='many_to_one')
    assert len(joined)==len(all_families)
    joined.to_csv(root/'T2-costs.csv',index=False)
if __name__=='__main__':
    for phase in sys.argv[1:]:make(phase)
    costs()
