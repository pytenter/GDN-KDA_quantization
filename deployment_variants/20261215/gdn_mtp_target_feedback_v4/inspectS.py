"""P6 independent admission. No output length estimates passed off as acceptance."""
from prepare import *
from plan import write
from pathlib import Path
import sys,numpy as np
from collections import Counter
from scan_analysis import csvout
from audit3 import audit
def use(tag):
    folder=Path('results')/tag
    spec=read(folder/'controller.json')
    m=read(folder/'manifest.json')
    if m['suite']=='diagnose':
        audit(tag)
    assert read(folder/'action-parity.json')['joint']>0
    rows=[];parity=[];checks=Counter()
    for p in folder.glob('breakdown-*.json'):
        z=read(p)
        rows += [dict(tag=tag,group=z['group'],method=z['method'],width=z['width'],mode=z['mode'],**x) for x in z['rows']]
    if rows:
        csvout(Path('analysis')/(tag+'-components.csv'),rows)
        table=[]
        for label in sorted({(x['mode'],x['name']) for x in rows}):
            v=[x for x in rows if (x['mode'],x['name'])==label]
            table.append(dict(mode=label[0],component=label[1],count=len(v),wall_us=np.median([r['wall_us'] for r in v]),gpu_us=np.median([r['gpu_us'] for r in v]) if v[0]['gpu_us'] is not None else None))
        csvout(Path('analysis')/(tag+'-components-summary.csv'),table)
        if tag.startswith('fastprice'):
            fee=float(np.median([r['wall_us'] for r in rows if r['name']=='native_decision']))*1.e-6
            write(Path('checks/priceS.json'),dict(fee=fee,tag=tag,note='Sync-bound standalone; includes dispatcher, draft features, GPU graph launch, classifier and readback.'))
    from datasetR import bank
    from jointR import bind,predict,decisions,charge,columns
    from historyR import current
    import torch
    for f in (folder/'requests').glob('*.json'):
        a=read(f);spec1=spec['joint'][a['group']].get(a['method'])
        if not spec1:continue
        rr=read(folder/'rounds'/f.name);mu=spec1['model'];pr=bind(mu,'cpu')
        mode=spec1['feedback']
        if mode=='none':continue
        for j,r in enumerate(rr):
            k=r['k'];n=r['valid_n']
            assert n==1+r['accepted'] and n<=k+1
            assert r['is_match']==r['raw_emitted'][:min(n,k)]
            assert r['raw_emitted'][:-1]==r['candidates'][1:n]
            assert list(range(1,min(k,14)+1))==r['decisions']
            assert len(r['target_rows'])==n and len(r['pairs'])==min(k,n)
            if mode in ('full','lean'):
                assert [int(q[-1]) for q in r['pairs']]==[1]*(n-1)+[0]*int(n<=k)
            r.update(pair=r['pairs'],target=r['target_rows'],x=r['features'])
            checks['all' if n==k+1 else 'partial' if n>1 else 'reject']+=1
            checks['flush']+=r['ring_before'][2]
        if not rr:continue
        # Only prior real rounds are visible to this independent CPU check
        h=bank(rr,spec['reliability'])[0]
        for j,r in enumerate(rr):
            k=r['k'];feat=columns(mu['features'])
            if j:
                ids=[q-17 for q in feat if q>=17]
                delta=float((torch.tensor(rr[j-1]['causal_h'])[ids]-h[j,ids]).abs().max())
                assert delta<2.e-4,(tag,f.name,j,delta)
            x=torch.tensor(r['x'])[None]
            logits=torch.stack([torch.cat([current(x,v)[0],h[j]])[feat] for v in r['decisions']])
            z=predict(logits,pr,mu['arch']).numpy()
            allp=np.zeros((1,14,16));allp[0,:len(z)]=z
            b=spec1['book'];price=charge(b,np.array([r['live_ctx']]),spec1['context'])
            go=decisions(allp,price,np.array([[b['rho']]]),spec1['rule'],spec1['edge'])[0]
            observed=[(15 if q==14 else -1) if go[q-1] else q for q in r['decisions']]
            assert observed==r['actions'],(tag,f.name,j,observed,r['actions'])
            checks['live_decisions']+=len(observed)
            for e in r['timeline']:parity.append(dict(group=a['group'],method=a['method'],key=a['key'],round=j,k=k,part=e['stage'],us=(e['end_ms']-e['start_ms'])*1000,wall_ns=r['wall_ns']))
    csvout(Path('analysis')/(tag+'-live.csv'),parity)
    write(Path('checks')/(tag+'-admission.json'),dict(covered=checks,files=len(rows),passed=True))
    print(checks,flush=True)
if __name__=='__main__':use(sys.argv[1])
