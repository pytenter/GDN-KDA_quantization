from pathlib import Path
import numpy as np,pandas as pd, sys,os,csv,json,math
from prepare import file_hash,read,DATASETS
from collections import Counter,defaultdict
from plan import write
A=Path('analysis');R=Path('results');T=Path('fit')
def dataset(pattern):
    return pd.concat([pd.read_csv(p) for p in sorted(A.glob(pattern))],ignore_index=True)
def pick(df,winners):
    return df[df.candidate==df.group.map(winners)].copy()
def agg(df,cols,num,den,weights=None,metrics=None):
    d=df.copy()
    if metrics:
        for col in metrics:d[col]=d[col]*d[weights]
    out=d.groupby(cols,sort=False)[[num,den]+([weights]+metrics if metrics else [])].sum().reset_index()
    out['tok_s']=out[num]/out[den]
    if metrics:
        for col in metrics:out[col]=out[col]/out[weights]
    return out
def perf(offline,cols):
    return agg(offline,cols,'tokens','seconds','prefixes',['depth','checks','short','deep','overhead_us'])
def calibrated():
    rows=[]
    ds=np.load(A/'dev.npz')
    shared=next(A.glob('p0-prefix.csv'))
    z=pd.read_csv(shared).query('method=="v2"').set_index('prefix')
    cv=z.loc[ds['prefix'],'fold'].to_numpy()
    for pred in ('logit-F1','hazard-F1','hazard-F12','hazard-F124','logit-F12','mlp32x32-F12'):
        for fold in range(4):
            file=T/pred/f'o{fold}.npz'
            if not file.exists():continue
            with np.load(file) as src:p=src['p']
            for g in DATASETS:
                mask=(cv==fold)&(ds['group']==g);y=ds['y'][mask]
                for m in (1,3,7):
                    prob=p[mask,m-1,:]
                    for j in range(10):
                        a=np.minimum((10*prob).astype(int),9)==j
                        if a.any():rows.append(dict(group=g,model=pred,m=m,bin=j,n=a.sum(),forecast=prob[a].sum(),observed=y[a].sum()))
    if not rows:return pd.DataFrame()
    b=pd.DataFrame(rows).groupby(['group','model','m','bin'])[['n','forecast','observed']].sum().reset_index()
    b['forecast']/=b.n;b['observed']/=b.n
    return b
def costs():
    c=defaultdict(list)
    for r in pd.read_csv(A/'bench.csv').to_dict('records'):
        for k in ['gpu_graph_us','numpy_us','torch_us','batched_cpu_us_per_sample']:c['CPU-GPU','both',r['model'],k].append(r[k])
    for tag in ['parts0','cost1','finaldiag1']:
        folder=R/tag
        if not (folder/'verified.json').exists():continue
        for f in sorted((folder/'parts').glob('*.json')):
            t=read(f)
            for u in t['trials']:
                for kind in ['gpu_us','wall_launch_us']:
                    c[tag,u['group'],'pick0',u['component']+'_'+kind].append(u[kind])
        for f in sorted((folder/'costs').glob('*.json')):
            t=read(f)
            for u in t['checks']:
                for k,x in [('host_s',1e6),('readback_s',1e6),('feature_ms',1e3),('predict_ms',1e3)]:
                    c[tag,t['group'],u['method'],k+'_us'].append(u[k]*x)
            for u in t['pieces']:c[tag,t['group'],'segment-'+str(u['end']-u['start']),'gpu_segment_us'].append(u['segment_ms']*1000)
        for f in sorted((folder/'rounds').glob('early:*:reader*json')):
            for r in read(f):
                key=(tag,r['group'],r['method'])
                stages=defaultdict(float)
                for z in r['timeline']:
                    u=(z['end_ms']-z['start_ms'])*1000
                    c[(*key,z['stage']+'_us_call')].append(u)
                    stages[z['stage']]+=u
                for stage in ('seed','feature','predict','draft_segment','draft_total','target_verify','draft_extend'):
                    c[(*key,stage+'_us_round')].append(stages[stage])
                for a in ('sync','switch','wall','forward_wall'):c[(*key,a+'_us_round')].append(r[a+'_ns']*.001)
                c[(*key,'host_outside_forward_us_round')].append((r['wall_ns']-r['forward_wall_ns'])*.001)
                c[(*key,'gpu_span_us_round')].append(r['gpu_interval_ms']*1000)
    return pd.DataFrame([dict(stage=a,group=b,method=m,component=k,n=len(v),mean=np.mean(v),median=np.median(v),p95=np.percentile(v,95)) for (a,b,m,k),v in c.items()])
def getdata():
    data={}
    selected=T/'screen-selection.json'
    if selected.exists():w={k:v['candidate'] for k,v in read(selected)['choice'].items()}
    else:w={g:'pick0' for g in DATASETS}
    p=pd.read_csv(A/'p0-prefix.csv')
    def diag(keys):
        d=p.groupby(keys,sort=False).agg(count=('k','size'),k=('k','mean'),L=('accepted','mean'),N=('N','mean'),ms=('adjusted_ms','mean'),checks=('checks','mean'),wasted=('wasted','mean'),missed=('missed','mean'),depth_loss=('depth_loss','mean'),exec_loss=('execution_loss','mean'),loss=('total_loss','mean'),tokens=('N','sum'),ms_sum=('adjusted_ms','sum')).reset_index()
        d['share']=d['count']/d.groupby(['group','method'])['count'].transform('sum')
        d['tok_s']=d.tokens*1000/d.ms_sum
        return d
    data['01_loss']=diag(['group','method','oracle_bin'])
    data['loss-total']=diag(['group','method'])
    p['confidence_band']=p.groupby(['group','method']).confidence.transform(lambda x:pd.qcut(x.rank(method='first'),4,labels=['Q1','Q2','Q3','Q4']))
    data['confidence']=diag(['group','method','confidence_band'])
    data['fixed']=pd.read_csv(A/'fixed.csv')
    z=p.melt(id_vars=['group','method'],value_vars=['k','oracle'],var_name='action',value_name='depth')
    z=z[(z.action=='k')|(z.method=='v2')].copy()
    z.loc[z.action=='oracle','method']='oracle'
    d=z.groupby(['group','method','depth']).size().reset_index(name='n');d['share']=d.n/d.groupby(['group','method']).n.transform('sum')
    data['depth-dist']=d
    z=pd.read_csv(A/'minimum-prefix.csv')
    z['k1']=z.k==1;z['k2']=z.k==2
    z['confidence']=z.groupby(['group','kmin']).first_p.transform(lambda x:pd.qcut(x.rank(method='first'),4,labels=['Q1','Q2','Q3','Q4']))
    for name,keys in [('02_min',['group','kmin']),('min-confidence',['group','kmin','confidence'])]:
        d=z.groupby(keys,sort=False).agg(n=('k','size'),k=('k','mean'),N=('N','sum'),s=('seconds','sum'),k1=('k1','mean'),k2=('k2','mean'),checks=('checks','mean')).reset_index()
        d['tok_s']=d.N/d.s;d['tpr']=d.N/d.n;data[name]=d
    x=pd.read_csv(A/'predictors.csv')
    data['03_features']=x[x.method.str.startswith(('hazard','logit'))]
    bench=costs();data['08_system']=bench
    q=bench[bench.stage=='CPU-GPU'].pivot(index='method',columns='component',values='median').reset_index()
    data['04_forecast']=x.merge(q,on='method',how='left')
    data['calibration']=calibrated()
    sc=dataset('sweep-*-?.csv')
    data['sweep']=perf(sc,['group','model','kind','set'])
    a=dataset('ablation-*-?.csv')
    b=pick(a,w)
    ref=b.iloc[0:0]; filt=pd.Series(False,index=sc.index);fixed=pd.Series(False,index=sc.index)
    candidates=read(T/'dev-controller.json')['shortlist']
    for g in DATASETS:
        n,alg,s=candidates[g][int(w[g][4:])]
        q=(sc.group==g)&(sc.model==n)
        filt|=q&(sc['set']==s);fixed|=q&(sc.kind==alg)
    data['05_value']=perf(sc[filt],['group','model','kind','set'])
    data['06_steps']=perf(sc[fixed],['group','model','kind','set'])
    data['07_intervals']=perf(b,['group','mode','method'])
    data['price']=agg(pick(dataset('ablation-*-?.price.csv'),w),['group','method','us'],'N','seconds')
    v=dataset('sweep-*-?.voi.csv')
    rows=[]
    for g in DATASETS:
        n,alg,s=candidates[g][int(w[g][4:])]
        j=v[(v.group==g)&(v.model==n)&(v.kind==alg)&(v['set']==s)]
        for (m,step),z in j.groupby(['m','b']):
            rows.append(dict(group=g,m=m,b=step,count=z['count'].sum(),chosen=z.chosen.sum(),paired_gain=np.average(z.paired_gain,weights=z['count']),beneficial=np.average(z.beneficial,weights=z['count'])))
    data['voi']=pd.DataFrame(rows)
    fractions=[]
    for g in DATASETS:
        q=Counter();locks=checks=0
        for path in A.glob(f'ablation-{g}-?.pairs.csv.gz'):
            d=pd.read_csv(path)
            for a in d[(d.method=='adaptive')&(d.candidate==w[g])].actions:
                for v in map(int,str(a).split()):
                    checks+=1
                    if v<0:q[-v]+=1
                    else:locks+=1
        for i in [0,1,2,3,4,6]:
            count=locks if i==0 else q[i]
            fractions.append(dict(group=g,action=i,count=count,share=count/checks))
    data['actions']=pd.DataFrame(fractions)
    for stage in ('screen','controls'):
        rows=[]
        for tag in sorted(R.glob(stage+'-dev-r*')):
            if not (tag/'verified.json').exists():continue
            for f in (tag/'requests').glob('*.json'):
                r=read(f);rows.append({k:r[k] for k in ['group','method','decode_tokens','decode_seconds']})
        if rows:data[stage]=agg(pd.DataFrame(rows),['group','method'],'decode_tokens','decode_seconds')
    return data
