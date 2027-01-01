"""Recompute the released table and independently cross-check point estimates from totals."""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
from pathlib import Path
import sys, math, json
from collections import defaultdict
import stats as s
from stats import require, rows, sha

def independent(data,table):
    z=defaultdict(lambda:[0.0]*7)
    for r in data:
        a=r['arm']
        if a=='ar':continue
        key=r['model'],r['dataset'],r['gpu'],a
        for j,k in enumerate(('rounds','decode_seconds','decode_tokens','calls','proposed','seconds','output_tokens')):
            z[key][j]+=float(r[k])
    def ratios(m,d,g,i,j):
        def get(k):
            n,t,o,c,p,e,a=z[m,d,g,s.ARMS[k]]
            return dict(output=o/n,time=t/n,calls=c/o,depth=p/n,decode=o/t,e2e=a/e)
        u,v=get(i),get(j)
        return {k:u[k]/v[k] for k in u}
    for q in table:
        m=q['model'];d=q['dataset'];i,j=map(s.LABEL.index,q['contrast'].split(' / '))
        for k in s.METRICS:
            vals=[]
            for dd in (s.TASKS if d=='GM5' else (d,)):
                cards=['0','1'] if dd in ('MT','GSM') else [str(s.MODELS.index(m))]
                vals.append(math.prod(ratios(m,dd,g,i,j)[k] for g in cards)**(1/len(cards)))
            point=100*(math.prod(vals)**(1/len(vals))-1)
            require(abs(point-float(q[k]))<1e-8,str(q)+' totals mismatch '+k)

def verify(path):
    for line in (path/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        require(Path(name).name==name and sha(path/name)==h,'checksum '+name)
    meta=json.loads((path/'protocol.json').read_text())
    require(meta['formal']==1536 and meta['merged']==3584 and meta['draws']==s.BOOT and meta['qual']==32,'protocol')
    data,drift=s.validate(s.pinned(path/'reuse.csv',s.OLD_SHA),rows(path/'timings.csv'),
                    s.pinned(path/'jobs.csv',s.JOBS_SHA),s.pinned(path/'reference.csv',s.REF_SHA))
    require(drift==rows(path/'cross_run.csv'),'cross-run comparison drift')
    for name,expected in s.analyze(data).items():
        saved=rows(path/(name+'.csv'))
        require(len(saved)==len(expected),'row count '+name)
        for a,b in zip(expected,saved):
            require(a.keys()==b.keys(),'fields '+name)
            for k,v in a.items():
                if str(v)!=b[k]:
                    require(not isinstance(v,str) and math.isclose(float(v),float(b[k]),rel_tol=1e-9,abs_tol=1e-8),f'{name} {k} {v}')
    independent(data,rows(path/'table2.csv')+rows(path/'by_workload.csv'))
    print('PASS: 1536 new + 2048 reused, 6 GM contrasts, 30 workload contrasts, 50000 draws and clustered sensitivity.')
if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
