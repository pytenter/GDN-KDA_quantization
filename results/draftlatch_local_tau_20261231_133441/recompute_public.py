"""Offline verification from anonymous paired measurements. Requires NumPy."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
def read(name):
    with (root/name).open(newline='') as f:return list(csv.DictReader(f))
def check(x,y):
    if abs(float(x)-float(y))>1e-8:raise ValueError((x,y))
def display(x):return float(100*np.expm1(x))
def save(name,values):
    dst=root/name
    if dst.exists():
        prior=read(name)
        assert len(prior)==len(values)
        for p,v in zip(prior,values):
            assert list(p)==list(v)
            for k,u in v.items():
                if isinstance(u,float):check(p[k],u)
                else:assert p[k]==str(u)
    else:
        with dst.open('x',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
for line in (root/'tables/SHA256SUMS').read_text().splitlines():
    hv,name=line.split('  ')
    assert Path(name).name==name and hashlib.sha256((root/'tables'/name).read_bytes()).hexdigest()==hv
items=read('anonymous.csv')
assert len(items)==4736
assert len({(r['phase'],r['model'],r['item'],r['turn'],r['block'],r['tau']) for r in items})==4736
ar={(r['model'],r['item'],r['turn']):r for r in items if r['arm']=='ar'}
assert len(ar)==256 and len({r['item'] for r in items})==112
for r in items:
    base=ar[r['model'],r['item'],r['turn']]
    assert all(r[c]==base[c] for c in ('gpu','dataset','subset','input_tokens','output_tokens','decode_tokens','stop'))
    assert float(r['seconds'])>float(r['decode_seconds'])>0 and float(r['ttft'])>0
    check(float(r['seconds'])-float(r['ttft']),r['decode_seconds'])
models=['9B','4B']
tasks=['MT','GSM','HE','8K','32K']
wts=[.25,.25,.25,.125,.125]
clocks=['decode','e2e']
limits={'screen':3456,'retest':1024,'seen':512,'added':512}
output=[];extras=[];decisions={};pairs=[]
for name in limits:
    stage='07_tau' if name=='screen' else '09_retest'
    part=[r for r in items if r['phase']==stage and r['arm']=='single104' and (name not in ('seen','added') or r['subset']==name)]
    assert len(part)==limits[name]
    arms=sorted({(r['block'],r['tau']) for r in part})
    ts=sorted({t for b,t in arms})
    assert len(ts)==(25 if name=='screen' else 4) and '0.40' in ts
    idx=[next(i for i,(_,t) in enumerate(arms) if t==a) for a in ts]
    refs=[arms.index((arms[i][0],'0.40')) for i in idx]
    overall=np.zeros((50001,2,2,len(ts)))
    portions={}
    bycard=np.zeros((2,2,2,len(ts)))
    def stats(key,s):
        for m in (*models,'Both'):
            x=s.mean(1) if m=='Both' else s[:,models.index(m)]
            for j,c in enumerate(clocks):
                if name=='retest' and key in ('Mean','32K'):
                    for ia,a in enumerate(ts):
                        for ib,b in enumerate(ts):
                            if ia==ib:continue
                            diff=x[:,j,ia]-x[:,j,ib]
                            lo,hi=np.quantile(100*np.expm1(diff[1:]),[.025,.975])
                            pairs.append(dict(stage=name,dataset=key,model=m,clock=c,tau=a,baseline=b,gain_pct=display(diff[0]),lo=float(lo),hi=float(hi)))
                bounds=np.quantile(100*np.expm1(x[1:,j]),[.025,.975],axis=0)
                for i,t in enumerate(ts):
                    g=display(x[0,j,i])
                    output.append(dict(stage=name,dataset=key,model=m,clock=c,tau=t,gain_pct=g,
                            lower95=float(bounds[0,i]),upper95=float(bounds[1,i])))
    for di,d in enumerate(tasks):
        panel=np.zeros_like(overall)
        for gi,g in enumerate(('0','1')):
            sub=[r for r in part if r['dataset']==d and r['gpu']==g]
            units=sorted({(r['entropy'],int(r['item'])) for r in sub})
            n=len(units)
            assert n==[8,16,16,8,8][di]//(1 if name=='retest' else 2)
            assert len(sub)==n*(2 if d=='MT' else 1)*2*len(arms)
            arr=np.zeros((n,2,2,len(arms)))
            counts=np.zeros_like(arr)
            for r in sub:
                ix=units.index((r['entropy'],int(r['item'])))
                mi=models.index(r['model']);ai=arms.index((r['block'],r['tau']))
                arr[ix,mi,:,ai]+=[float(r[c]) for c in ['decode_seconds','seconds']]
                counts[ix,mi,:,ai]+=[int(r[c]) for c in ['decode_tokens','output_tokens']]
            assert np.all(counts==counts[:,:,:,:1]) and np.min(arr)>0
            rng=np.random.default_rng(446+2*di+gi)
            wt=np.ones((50001,n))
            for h in sorted({k for k,_ in units}):
                sel=[l for l,(k,_) in enumerate(units) if k==h]
                wt[1:,sel]=rng.multinomial(len(sel),[1/len(sel)]*len(sel),size=50000)
            for begin in range(0,50001,2048):
                sl=slice(begin,begin+2048)
                totals=(wt[sl]@arr.reshape(n,-1)).reshape(-1,2,2,len(arms))
                ratio=np.log(totals[:,:,:,refs]/totals[:,:,:,idx])
                if begin==0:bycard[gi]+=wts[di]*ratio[0]
                panel[sl]+=.5*ratio
        stats(d,panel)
        overall+=wts[di]*panel
        portions[d]=panel[0].mean(0)
    stats('Mean',overall)
    main=overall.mean(1)
    bench=[portions[d] for d in tasks[:3]]+[.5*(portions['8K']+portions['32K'])]
    rank=sorted(range(len(ts)),key=lambda i:(-round(main[0,0,i],12),abs(int(ts[i][-2:])-40),ts[i]))
    decisions[name]=[ts[i] for i in rank]
    for j,c in enumerate(clocks):
        radius=np.quantile(np.ptp(main[1:,j]-main[0,j],axis=1),.95)
        for i,t in enumerate(ts):
            x=main[0,j,i]
            s=radius if t!='0.40' else 0.
            tmp=dict(stage=name,clock=c,tau=t,gain_pct=display(x),
                    family_low=display(x-s),family_high=display(x+s),
                    gpu0=display(bycard[0,:,j,i].mean()),gpu1=display(bycard[1,:,j,i].mean()))
            for k,b in enumerate(('MT','GSM','HE','SPEED')):
                tmp['without_'+b]=display(np.mean([v[j,i] for z,v in enumerate(bench) if z!=k]))
            extras.append(tmp)
    if name in ('screen','retest'):
        table=read('tables/'+name+'_comparison.csv')
        data={(z['dataset'],z['model'],z['clock'],z['tau']):z for z in output if z['stage']==name}
        assert len(table)==len(data)==(900 if name=='screen' else 144)
        for row in table:
            z=data[row['dataset'],row['model'],row['clock'],row['tau']]
            for x,y in [('gain_pct','gain_pct'),('lo95_point_pct','lower95'),('hi95_point_pct','upper95')]:
                check(row[x],z[y])
        tab=read('tables/'+name+'_ranking.csv')
        assert decisions[name]==[z['tau']for z in tab]
        for row in tab:
            z=next(z for z in extras if z['stage']==name and z['clock']=='decode' and z['tau']==row['tau'])
            for label in ('gain','gpu0','gpu1','without_MT','without_GSM','without_HE','without_SPEED'):
                check(row[label+'_pct'],z[label] if label!='gain' else z['gain_pct'])
            check(row['lo95_family_pct'],z['family_low'])
            check(row['hi95_family_pct'],z['family_high'])
        print(name,len(data),'points, intervals, card and leave-one-benchmark comparisons passed')
for r in read('tables/passes.csv'):
    for p,s in [('screen','screen'),('retest','retest'),('retest_seen','seen'),('retest_added','added')]:
        gain=next(z['gain_pct'] for z in extras if z['stage']==s and z['tau']==r['tau'] and z['clock']=='decode')
        check(gain,r[p+'_pct'])
assert [t for t in decisions['screen'] if t!='0.40'][:3]==[r['tau']for r in read('tables/passes.csv')][1:]
save('retest_pairwise.csv',pairs)
audit=[]
for ph in ('07_tau','09_retest'):
    for g in ['0','1']:
        for m in models:
            group=[r for r in items if r['phase']==ph and r['model']==m and r['gpu']==g]
            for b,t in sorted({(r['block'],r['tau']) for r in group}):
                s=[r for r in group if r['tau']==t and r['block']==b]
                total=sum(float(r['seconds']) for r in s)
                audit.append(dict(phase=ph,gpu=g,model=m,block=b,tau=t or 'AR',n=len(s),
                            observed_shared=sum(int(r['shared_samples'])>0 for r in s),
                            near_shared=sum(int(r['near_shared']) for r in s),
                            time_in_flagged_requests_pct=100*sum(float(r['seconds']) for r in s if int(r['shared_samples'])>0)/total))
save('load_by_threshold.csv',audit)
save('split_points.csv',output);save('sensitivity.csv',extras)
print('Verified paired coverage, top three, retest order, seen and added subsets')
detail=[]
for name,phase in [('screen','07_tau'),('retest','09_retest')]:
    data=[r for r in items if r['phase']==phase and r['arm']=='single104']
    stages=read('tables/'+name+'_by_gpu.csv')
    for r in stages:
        group=[v for v in data if all(v[c]==r[c]for c in ('gpu','dataset','model','tau','block'))]
        assert len({v['item']for v in group})==int(r['units'])
        def add(c):return sum(float(v[c]) for v in group)
        for c in ('decode_tokens','output_tokens','seconds','decode_seconds'):check(add(c),r[c])
        for c,v in [('decode_tok_s',add('decode_tokens')/add('decode_seconds')),('e2e_tok_s',add('output_tokens')/add('seconds')),('mean_depth',add('proposed')/add('rounds')),('calls_per_1k_decode',1000*add('calls')/add('decode_tokens'))]:
            check(v,r[c])
    print(name,len(stages),'card/clock/round aggregates verified')
    for m in models:
        for d in tasks+['Pooled']:
            for b,t in sorted({(r['block'],r['tau'])for r in data}):
                gp=[r for r in data if r['model']==m and (d=='Pooled' or r['dataset']==d) and r['tau']==t and r['block']==b]
                def agg(c):return sum(float(v[c])for v in gp)
                n=int(agg('rounds'));deliv=int(agg('decode_tokens'))
                detail.append(dict(stage=name,model=m,dataset=d,block=b,tau=t,requests=len(gp),rounds=n,
                    depth=agg('proposed')/n,accepted=agg('accepted')/n,tokens_per_round=deliv/n,wall_ms=1000*agg('decode_seconds')/n,
                    calls_per_1k=agg('calls')*1000/deliv,decode_tok_s=deliv/agg('decode_seconds'),e2e_tok_s=agg('output_tokens')/agg('seconds')))
save('mechanism.csv',detail)
card_panel=[]
for model in models:
    for gpu in ['0','1']:
        for d in tasks:
            bytau={}
            for t in decisions['retest']:
                subset=[z for z in items if z['phase']=='09_retest' and z['model']==model and z['dataset']==d and z['gpu']==gpu and z['tau']==t]
                bytau[t]={(z['item'],z['turn']):z for z in subset}
            ref=bytau['0.40']
            for tau,sub in bytau.items():
                assert set(sub)==set(ref)
                a=sum(float(z['decode_seconds'])for z in ref.values())
                b=sum(float(z['decode_seconds'])for z in sub.values())
                diff=sorted([(float(z['decode_seconds'])-float(ref[k]['decode_seconds']),k)for k,z in sub.items()],reverse=True)
                card_panel.append(dict(model=model,gpu=gpu,dataset=d,tau=tau,n=len(sub),comparison_decode_s=b,control_decode_s=a,
                  gain_pct=100*(a/b-1),delta_s=b-a,top3_increases_s=sum(max(0,z[0]) for z in diff[:3]),
                  top3_shared_both=sum(int(sub[k]['shared_samples'])>0 and int(ref[k]['shared_samples'])>0 for v,k in diff[:3] if v>0)))
save('retest_card_contrasts.csv',card_panel)
