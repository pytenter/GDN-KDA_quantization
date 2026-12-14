"""Recompute the ring control and depth study from raw authenticated branches."""
import csv,gzip,sys,itertools,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from check_stage import audit
from prepare import read
from plan import write

def csvout(f,rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with f.open('w',newline='') as w:
        y=csv.DictWriter(w,fieldnames=cols);y.writeheader();y.writerows(rows)

def read_run(root,partial=False):
    check=audit(root,not partial)
    cfg=read(root/'manifest.json')
    k=cfg['depths'][-1]
    data={};excluded=[]
    for case in read(root/'plan.json'):
        f=case['key']+'.json'
        if not (root/'receipts'/f).exists():continue
        rows=read(root/'prefixes'/f)
        for r in rows:
            z=sorted(r['rows'],key=lambda v:(v['k'],v['repeat']))
            base=z[::3]
            c=base[-1]['candidates']
            reject=dict(
                unstable=any(v['candidates']!=base[v['k']-1]['candidates'] or v['raw_output']!=base[v['k']-1]['raw_output'] for v in z),
                nonnested=any(v['candidates']!=c[:v['k']+1] for v in z),
                mismatch=any(v['raw_output']!=v['reference_raw_output'] for v in z),
                nonmonotone=any(a['accepted']>b['accepted'] for a,b in zip(base,base[1:])),
                boundary=case['archived_output_tokens']-r['position']<16 or any(t in [248044,248046] for v in z for t in v['raw_output']))
            if any(reject.values()):
                excluded.append(dict(group=case['group'],key=case['key'],prefix=r['hash'],**reject))
                continue
            t=np.array([v['wall_ns']*1e-9 for v in z]).reshape(k,3)
            n=np.array([len(v['raw_output']) for v in base])
            assert np.array_equal(n,1+np.minimum(np.arange(1,k+1),n[-1]-1))
            stage={}
            if cfg.get('profile'):
                for name in ('proposal','verify_inclusive','target_graph','commit','extend','gdn_flush'):
                    stage[name]=np.array([v['stages_ms'][name] for v in z]).reshape(k,3).mean(1)
            data[r['hash']]=dict(key=case['key'],prompt=case['prompt_tokens'],pos=r['position'],g=case['group'],
                    n=n,t=t,x=np.array(r['metrics']),p=np.prod([x[0] for x in r['metrics'][:3]]),c=c,
                    output=[v['raw_output'] for v in base],stages=stage,peak=np.array([v['peak_alloc'] for v in z]).reshape(k,3).max(1),
                    orig=r['natural_flush'],guard=bool(r['physical_ring'][-1]),write_pos=r['wp'])
    return data,excluded,check

def oracle(n,t):
    rho=float(np.max(n.sum(0)/t.sum(0)));i=np.arange(len(n))
    for _ in range(60):
        choice=(n-rho*t).argmax(1)
        updated=n[i,choice].sum()/t[i,choice].sum()
        if abs(updated-rho)<1e-10:return choice,updated
        rho=updated
    raise ArithmeticError('oracle failed')

def rate(n,t):return n.sum(0)/t.sum(0)
def summarise(root,kind='scan',partial=False):
    out=root/('analysis' if not partial else 'interim' if kind=='scan' else 'short-check')
    out.mkdir(exist_ok=True)
    sets={};summary={};excluded=[]
    for ring in (32,16):
        for tag in (kind,'detail') if kind=='scan' else (kind,):
            folder=root/'results'/f'{tag}-{ring}'
            if partial and not (folder/'graphs.json').exists():continue
            d,drops,counts=read_run(folder,partial)
            if not d:continue
            sets[tag,ring]=d
            excluded.extend(dict(ring=ring,stage=tag,**r) for r in drops)
            summary[f'{tag}-{ring}']=dict(counts=counts,strict=len(d),excluded=len(drops),
                    guarded=sum(r['guard'] and not r['orig'] for r in d.values()))
    csvout(out/'exclusions.csv',excluded)
    write(out/'inventory.json',summary)
    if (kind,32) not in sets:return
    T=defaultdict(list)
    for group in ('speed8','speed32'):
        base=sets[kind,32]
        h=sorted(h for h,v in base.items() if v['g']==group)
        if not h:continue
        r=[base[k] for k in h]
        keys=np.array([v['key'] for v in r])
        p=np.array([v['p'] for v in r])
        x=np.stack([v['x'] for v in r])
        n=np.stack([v['n'] for v in r])
        raw=np.stack([v['t'] for v in r]);t=raw.mean(2)
        peak=np.stack([v['peak'] for v in r]).max(0)/2**30
        y=(n[:,-1:]-1)>=np.arange(1,16)
        ctx=np.array([v['prompt']+v['pos']-1 for v in r])
        if kind=='scan':
            np.savez_compressed(out/f'{group}.npz',n=n,t=t,raw=raw,x=x,y=y,key=keys,prefix=h,ctx=ctx,
                position=[v['pos'] for v in r],flush=[v['guard'] for v in r])
        ids,inv=np.unique(keys,return_inverse=True)
        weights=np.random.default_rng(98421).multinomial(len(ids),np.ones(len(ids))/len(ids),10000)
        cluster=lambda a:np.stack([np.bincount(inv,weights=col,minlength=len(ids)) for col in a.T],1)
        draws=(weights@cluster(n))/(weights@cluster(t))
        rates=rate(n,t)
        ref=rates[:7].max()
        details=sets.get(('detail',32),{})
        trace=[details[q] for q in h if q in details and details[q]['c']==base[q]['c'] and details[q]['output']==base[q]['output']]
        def stages(logs,j):
            return {k+'_ms':np.mean([d['stages'][k][j] for d in logs]) for k in logs[0]['stages']} if logs else {}
        for i in range(15):
            real=raw[:,i,:]
            lo,hi=np.quantile(draws[:,i],[.025,.975])
            T['3-fixed'].append(dict(group=group,k=i+1,positions=i+2,prefixes=len(n),prompts=len(ids),tok_s=rates[i],
                ci025=lo,ci975=hi,commits=n[:,i].mean(),accept=n[:,i].mean()-1,full=y[:,i].mean(),
                wall_ms=t[:,i].mean()*1e3,peak_alloc_GiB=peak[i],graph_target=1.,graph_extend=1.,
                graph_proposal=None if i==0 else 1.,detail_N=len(trace),**stages(trace,i)))
            prev=n[:,i-1] if i else np.ones(len(n))
            benefit=n[:,i]-prev
            times=(t[:,i]-t[:,i-1]).mean() if i else None
            fields={k:val-stages(trace,i-1)[k] for k,val in stages(trace,i).items()} if i else {}
            T['4-marginal'].append(dict(group=group,extra=i+1,N=len(n),gain=(benefit>0).sum(),
                  unconditional=benefit.mean(),eligible=y[:,i-1].sum() if i else len(n),
                  conditional=benefit.sum()/max(1,y[:,i-1].sum()) if i else benefit.mean(),
                  wall_delta_ms=times*1000 if i else None,rho=ref,
                  net_tokens=benefit.mean()-ref*times if i else None,detail_N=len(trace),**fields))
        for cap in (5,7,9,12,15):
            a,b=n[:,:cap],t[:,:cap]
            fixed=rate(a,b); k=fixed.argmax()
            choice,upper=oracle(a,b)
            req,request=oracle(cluster(a),cluster(b))
            ii=np.arange(len(n))
            ub=(weights@np.bincount(inv,weights=a[ii,choice]))/(weights@np.bincount(inv,weights=b[ii,choice]))
            low,high=np.quantile((ub/draws[:,k]-1)*100,[.025,.975])
            T['5-oracle'].append(dict(group=group,Kmax=cap,N=len(a),best_k=int(k)+1,fixed=fixed[k],
                prompt_oracle=request,round_oracle=upper,round_gain_pct=(upper/fixed[k]-1)*100,
                ci_low_fixed_actions=low,ci_high_fixed_actions=high,cap_rate=np.mean(choice==cap-1)))
            if cap==15:
                for j,key in enumerate(keys):
                    T['oracle-by-prefix'].append(dict(group=group,key=key,position=r[j]['pos'],prefix=h[j],p123=p[j],
                                oracle_k=choice[j]+1,request_k=req[inv[j]]+1,accepted=n[j,-1]-1))
        for left,right in zip([0,.5,.7,.9,.95,.99],[.5,.7,.9,.95,.99,1]):
            bucket=(p>=left)&((p<right) if right<1 else p<=1)
            for condition in (0,3,7):
                take=bucket&(n[:,-1]>=condition+1)
                T['6-confidence'].append(dict(group=group,lo=left,hi=right,given=condition,count=take.sum(),
                       prompts=len(set(keys[take])),mean_oracle_k=(choice[take]+1).mean() if take.any() else None,
                       **{f'P{j}':y[take,j-1].mean() if take.any() else None for j in range(1,16)}))
        short=sets.get((kind,16),{})
        if short:
            agree=[q for q in h if q in short and short[q]['c']==base[q]['c'][:8] and short[q]['output']==base[q]['output'][:7]]
            if not agree:continue
            for i in range(7):
                item=dict(group=group,k=i+1,positions=i+2,matched=len(agree),both_valid=sum(q in short for q in h))
                for w in (16,32):
                    match=[sets[kind,w][q] for q in agree]
                    subset=sets.get(('detail',w),{})
                    refs=[subset[q] for q in agree if q in subset and subset[q]['output']==sets[kind,w][q]['output']]
                    sec=np.array([v['t'][i].mean() for v in match])
                    item.update({f'W{w}_{k}':v for k,v in dict(ms=sec.mean()*1e3,tok_s=sum(v['n'][i] for v in match)/sec.sum(),
                        peak_gib=max(v['peak'][i] for v in match)/2**30,flush=np.mean([v['guard'] for v in match]),
                        detail_N=len(refs),**stages(refs,i)).items()})
                item.update(delta_pct=(item['W32_tok_s']/item['W16_tok_s']-1)*100,fastest=16 if item['W16_ms']<item['W32_ms'] else 32)
                T['2-ring'].append(item)
    for name,rows in T.items():csvout(out/(name+'.csv'),rows)
    print(summary)
if __name__=='__main__':summarise(Path(sys.argv[1]),'smoke' if '--smoke' in sys.argv else 'scan','--partial' in sys.argv)
