"""Independently recompute paired changes from paired per-request totals.
Input is a verified DL1536_Results directory. No GPU or text data.
"""
from pathlib import Path
import csv, os, sys, math
for v in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
if not __debug__:raise SystemExit('Enable assertions')
B=50000
unpack=Path(sys.argv[1])
dest=Path(__file__).resolve().parent
def read(f):
    with (unpack/f).open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
data=read('reuse.csv')+read('timings.csv')
assert len(data)==3584
anchors={(r['model'],r['dataset'],r['contrast']):r for name in ['table2.csv','by_workload.csv','sensitivity.csv'] for r in read(name)}
seeds={'MT':446,'GSM':448,'8K':452,'RB':4461,'AH':4462}
arms=('static5','stepwise','single104')
pairs=[(1,0,'Step / S5'),(2,1,'DL / Step'),(2,0,'DL / S5')]
metrics=['output','time','calls','depth','decode','e2e']
rawcols=['decode_tokens','decode_seconds','rounds','calls','proposed','output_tokens','seconds']
def one_gpu(model,task,g,cluster):
    rows=[r for r in data if r['model']==model and r['gpu']==str(g) and r['dataset']==task and r['arm'] in arms]
    groups={}
    for r in rows:
        u=r['unit']
        if cluster and u=='RB-00-2255':u='RB-00-0932'
        z=groups.setdefault((r['stratum'],u),np.zeros((3,7)))
        z[arms.index(r['arm'])]+=np.array([float(r[k]) for k in rawcols])
    assert groups
    sums=np.zeros((B+1,21))
    rng=np.random.Generator(np.random.PCG64(4463 if cluster else (seeds[task]+(g if task in ('MT','GSM') else 0))))
    for st in sorted({s for s,u in groups}):
        vals=np.array([groups[key].flatten() for key in sorted(groups) if key[0]==st])
        n=len(vals)
        sums[0]+=vals.sum(axis=0)
        sums[1:]+=rng.multinomial(n,np.ones(n)/n,B)@vals
    tokens,sec,n,calls,prop,alltok,totsec=sums.reshape(B+1,3,7).transpose(2,0,1)
    assert np.all(tokens==tokens[:,[0]]) and np.all(alltok==alltok[:,[0]])
    measures=np.stack([tokens/n,sec/n,calls/tokens,prop/n,tokens/sec,alltok/totsec],axis=2)
    return np.log(measures)
rows=[]
def summarize(model,dataset,mat):
    for a,b,name in pairs:
        delta=np.expm1(mat[:,a]-mat[:,b])*100
        assert np.allclose((1+delta[:,0]/100)/(1+delta[:,1]/100),1+delta[:,4]/100)
        anchor=anchors[model,dataset,name]
        for i,metric in enumerate(metrics):
            point=delta[0,i]
            l,h=np.percentile(delta[1:,i],[2.5,97.5])
            assert math.isclose(float(anchor[metric]),point,abs_tol=1e-8)
            if metric=='decode':
                assert abs(float(anchor['lo95'])-l)<1e-8 and abs(float(anchor['hi95'])-h)<1e-8
            rows.append(dict(model=model,dataset=dataset,contrast=name,metric=metric,change_pct=point,lo95=l,hi95=h))
for m in ('9B','4B'):
    measured={}
    for d in seeds:
        z=np.mean([one_gpu(m,d,g,False) for g in ((0,1) if d in ('MT','GSM') else (0 if m=='9B' else 1,))],axis=0)
        measured[d]=z
        summarize(m,d,z)
    grouped=one_gpu(m,'RB',0 if m=='9B' else 1,True)
    summarize(m,'RB_cluster79',grouped)
    summarize(m,'GM5_cluster79',np.mean([grouped if k=='RB' else v for k,v in measured.items()],axis=0))
    summarize(m,'GM5',np.mean(list(measured.values()),axis=0))
    summarize(m,'new3_4090',np.mean(list(measured.values())[2:],axis=0))
    summarize(m,'old2_4090D',np.mean(list(measured.values())[:2],axis=0))
    for k in seeds:summarize(m,'without_'+k,np.mean([v for d,v in measured.items() if d!=k],axis=0))
assert len(rows)==540
with (dest/'intervals.csv').open('w',encoding='utf-8',newline='') as h:
    w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
print('PASS | 540 changes and 90 paired decode intervals match. Additional intervals are pointwise, stratified, 50,000 draws.')
