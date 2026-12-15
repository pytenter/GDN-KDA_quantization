"""Summarize isolated wall/GPU costs; never sum overlapping timeline scopes."""
import pandas as pd,numpy as np
from pathlib import Path
from prepare import *
def statistics(tags):
    rows=[];markers=[];records=[];heads=[]
    for t in tags:
        root=Path('results')/t
        if not (root/'verified.json').exists():continue
        gpu=read(root/'verified.json')['device']
        ctrl=read(root/'controller.json')
        if (root/'heads.json').exists():heads.extend(dict(gpu=gpu,**r) for r in read(root/'heads.json'))
        for path in root.glob('breakdown*.json'):
            d=read(path)
            for r in d['rows']:rows.append(dict(tag=t,card=gpu,mode=d['mode'],width=d['width'],method=d['method'],group=d['group'],**r))
        for path in (root/'requests').glob('*.json'):
            r=read(path);m=r['method'];g=r['group'];entry=ctrl['joint'][g][m]
            rr=read(root/'rounds'/path.name)
            first=next((j for j,z in enumerate(rr) if z['k']>=2),-1)
            for j,z in enumerate(rr):
                if j in (0,first):continue
                label=dict(tag=t,card=gpu,method=m,mode=entry['feedback'],group=g)
                records.append(dict(**label,k=z['k'],round=j,accepted=z['accepted'],checks=len(z['decisions']),wall_us=z['wall_ns']/1e3,wait_us=z['sync_ns']/1e3,switch_us=z['switch_ns']/1e3))
                for e in z['timeline']:
                    markers.append(dict(**label,k=z['k'],round=j,component=e['stage'],gpu_us=(e['end_ms']-e['start_ms'])*1000))
    out=Path('report/selection');out.mkdir(exist_ok=True,parents=True)
    if heads:
        df=pd.DataFrame(heads)
        df.to_csv(out/'T8-heads.csv',index=False)
        d=df.groupby(['gpu','name','arch','width','parameters'])[['gpu_us','host_us']].agg(['mean','median',lambda v:v.quantile(.95)])
        d.columns=['_'.join(x).replace('<lambda_0>','p95') for x in d.columns]
        d.to_csv(out/'T8-heads-summary.csv')
    summary=[]
    for name,source,keys,times in [('micro',rows,['name'],['wall_us','gpu_us']),('stages',markers,['component'],['gpu_us']),('rounds',records,[],['wall_us','wait_us','switch_us'])]:
        df=pd.DataFrame(source)
        df.to_csv(out/('T8-'+name+'.csv'),index=False)
        for cells,p in df.groupby(['tag','card','method','mode','group']+keys):
            for unit in times:
                v=p[unit].dropna()
                if len(v):summary.append(dict(scope=name,tag=cells[0],gpu=cells[1],method=cells[2],mode=cells[3],group=cells[4],component=cells[5] if keys else name,measure=unit,mean=v.mean(),median=v.median(),P95=v.quantile(.95),n=len(v)))
    pd.DataFrame(summary).to_csv(out/'T8.csv',index=False)
    print('T8',len(rows),len(markers),len(records))
if __name__=='__main__':statistics(['costsR','fastprice','checkdevS0','checkdevS1','checkfinalS0','checkfinalS1'])
