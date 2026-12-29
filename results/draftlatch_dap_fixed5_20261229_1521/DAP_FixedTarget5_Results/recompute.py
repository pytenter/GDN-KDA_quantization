"""Independent aggregate-only verification. Run with Python 3.11 and NumPy 2.3.5."""
import os
for t in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[t]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import csv, json, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def check(ok,ctx):
    if not ok: raise ValueError(ctx)
def close(x,y):
    check(abs(float(x)-float(y))<2e-11, (x,y))
def rows(folder,k):
    with (folder/(k+'.csv')).open(encoding='utf-8',newline='') as fp:
        return list(csv.DictReader(fp))
def verify(folder,tag):
    v=json.loads((folder/'validation.json').read_text(encoding='utf8'))
    check(v['source']==tag and v['device']=='cpu' and v['verified'] and v['suffix_nan_invariance'],'batch')
    if tag=='P1':
        check(v['reference_function_equal'] and v['r2_matched'],'historical pins')
    inv=[x for x in rows(folder,'data_inventory') if x['batch']==tag]
    for k,n in [('requests',64),('rounds',22888),('tail',237),('eligible',22651),('positive',7435)]:
        check(sum(int(x[k]) for x in inv)==n,k)
    for x in inv:
        check(x['frozen_sha256']==v['model_hashes'][x['model']],'config')
        check(int(x['values'])==(14 if tag=='P1' else 15)*int(x['rounds']),'coverage')
    boot=rows(folder,'bootstrap')
    prompts=rows(folder,'per_prompt')
    suff=rows(folder,'sufficient')
    totals=[dict(x,metric=metric) for metric in ('auroc','brier') for x in rows(folder,metric)]+rows(folder,'reachable_depth4')
    check((len(boot),len(prompts),len(suff),len(totals))==(8,128,512,16),'output counts')
    check(len({(r['model'],r['context'],r['scope']) for r in boot})==8,'distinct cells')
    index={(c['model'],c['context']):c for c in v['cells']}
    check(len(index)==4 and sum(c['reachable'] for c in index.values())==8172,'reach')
    for b in boot:
        def subset(x):
            return all(x[k]==b[k] for k in ('model','context','scope','source'))
        q=sorted(filter(subset,prompts),key=lambda r:r['prompt'])
        ids=[r['prompt'] for r in q]
        check(b['source']==tag and len(q)==len(set(ids))==16 and b['draws']=='10000' and b['seed']=='446','design')
        c=index[b['model'],b['context']]
        check(c['counts_match'] and c['m3_validated'],'anchor')
        if tag=='P1':
            check(c['max_abs_vs_scores']==0 and c['public_pairs']==4*c['N'],'published')
        else:
            check(c['force_side_depth_mismatches']==0,'policy')
        n=np.array([int(r['N']) for r in q])
        pos=np.array([int(r['positive']) for r in q])
        neg=n-pos
        check(all((neg>0)&(pos>0)) and all(r['note']=='both' for r in q),'observed labels')
        check((sum(n),sum(pos))==(int(b['N']),int(b['positive']))==
              ((c['N'],c['positive']) if b['scope']=='all' else (c['reachable'],c['reachable_positive'])),'sample')
        strata=[(r['card'] if tag=='P1' else '0', r['entropy']) for r in q]
        check(sorted(Counter(strata).values())==([4]*4 if tag=='P1' else [8]*2),'strata')
        rng=np.random.Generator(np.random.PCG64(446))
        w=np.ones((10001,16),dtype=np.int64)
        for group in sorted(set(strata)):
            loc=[i for i,t in enumerate(strata) if t==group]
            w[1:,loc]=rng.multinomial(len(loc),np.full(len(loc),1/len(loc)),10000)
        data={'auroc':[], 'brier':[]}
        for m in range(1,5):
            z=[x for x in suff if subset(x) and int(x['depth'])==m]
            check([x['prompt'] for x in z]==ids,'matrix order')
            check(all((int(x['N']),int(x['positive']))==(n[i],pos[i]) for i,x in enumerate(z)),'support')
            u=np.array([[int(r[f'U2_{j+1:02d}']) for j in range(16)] for r in z],dtype=np.int64)
            e=np.array([float(r['SSE']) for r in z])
            check(((0<=u)&(u<=2*np.outer(pos,neg))).all() and ((e>=0)&(e<=n)).all(),'ranges')
            for i,r in enumerate(q):
                close(r['auroc_m'+str(m)],u[i,i]/(2*pos[i]*neg[i]))
                close(r['brier_m'+str(m)],e[i]/n[i])
            data['auroc'].append(np.einsum('ti,ij,tj->t',w,u,w)/(2*(w@pos)*(w@neg)))
            data['brier'].append(np.einsum('ti,i->t',w,e)/(w@n))
        for met in data:
            t,=[r for r in totals if subset(r) and r['metric']==met]
            sign=1 if met=='auroc' else -1
            X=np.array(data[met])
            for i in range(4):close(t[f'm{i+1}'],X[i,0])
            if b['scope']=='all':
                close(X[2,0],c['m3_'+met])
                check(round(X[2,0],6)==c['m3_'+met+'_reference'],'published metric')
            for i,j in [(1,4),(1,2),(2,3),(3,4)]:
                label=f'{met}_{i}{j}_'
                delta=sign*(X[j-1]-X[i-1])
                lo,hi=np.percentile(delta[1:],[2.5,97.5])
                close(b[label+'low'],lo);close(b[label+'high'],hi)
                close(b[label+'change'],delta[0]);close(t[f'delta{i}{j}'],delta[0])
                check(int(b[label+'valid'])==len(delta)-1,'draw count')
                for r in q:
                    d=sign*(float(r[f'{met}_m{j}'])-float(r[f'{met}_m{i}']))
                    close(d,r[f'{met}_delta{i}{j}'])
                    if (i,j)==(1,4):
                        check(r[met+'_direction']==('improved' if d>0 else 'declined' if d<0 else 'tied'),'direction')
            for label in ('improved','tied','declined','na'):
                check(sum(r[met+'_direction']==label for r in q)==int(b[met+'_'+label]),'prompt counts')
        print(tag,b['model'],b['context'],b['scope'],b['N'],'PASS')
    return index
if __name__=='__main__':
    manifest=root/'CHECKSUMS.sha256'
    if manifest.exists():
        for ln in manifest.read_text().splitlines():
            h,nm=ln.split('  ',1)
            p=(root/nm).resolve()
            check(p.is_relative_to(root) and hashlib.sha256(p.read_bytes()).hexdigest()==h,nm)
    a=verify(root,'P1')
    b=verify(root/'replication_p01','P0-1')
    check(a.keys()==b.keys(),'keys')
    for k in a:check(a[k]['comparison']==b[k]['comparison'],'two archive digests')
    print('PASS 2 archives, 16 cells, 10000 paired draws per cell, 22651 eligible rounds counted once.')

