"""Read-only local analysis of P3.3a exports. Writes only to the separate review folder."""
import csv, gzip, hashlib, json, math, sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

D=Path(sys.argv[1])
O=Path(sys.argv[2])
O.mkdir(exist_ok=True,parents=True)
plans=Path(__file__).resolve().parent/'plans'
def load(path):
    return json.loads((D/path).read_bytes())
def rows(path):
    with (D/path).open(newline='') as f:
        return list(csv.DictReader(f))
def dump(path,data):
    assert data
    with (O/path).open('w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(data[0]))
        c.writeheader()
        c.writerows(data)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def close(x,y):
    assert math.isclose(float(x),float(y),abs_tol=1.e-7), (x,y)
def rates(a):
    return sum(int(r['N']) for r in a)*1e9/sum(int(r['ns']) for r in a)
def total(a,t):
    return sum(int(r[t]) for r in a)
def by(data,*fields):
    ret=defaultdict(list)
    for r in data:
        ret[tuple(r[f] for f in fields)].append(r)
    return ret
def grouped(data,*fields):
    g=by(data,*fields)
    assert all(len(x)==1 for x in g.values())
    return {k:x[0] for k,x in g.items()}
def auc(y,p):
    neg=np.sort(p[y==0]);pos=p[y==1]
    return (np.searchsorted(neg,pos,'left')+np.searchsorted(neg,pos,'right')).sum()/(2.*len(neg)*len(pos))
info={x['key']:x for x in rows('inputs.csv') if x['group']=='speed32'}
keys=sorted(info)
proto=load('protocol.json')
for name,h in proto['schedule']['files'].items():
    assert sha(plans/name)==h
assert len(keys)==16 and Counter(r['entropy'] for r in info.values())=={'high':8,'low':8}
assert sorted(Counter(r['fold'] for r in info.values()).values())==[4]*4
rng=np.random.default_rng(321219)
W=np.zeros((10000,16),dtype=np.float64)
for e in ['high','low']:
    W[:,[i for i,k in enumerate(keys) if info[k]['entropy']==e]]=rng.multinomial(8,[.125]*8,10000)
def estimates(d):
    lo,hi=np.quantile(d,[.025,.975])
    return dict(low95=lo,high95=hi)
def predictive():
    lab={r['prefix_sha']:int(r['L']) for r in rows('labels.csv') if r['eligible']=='1'}
    meta=grouped(rows('metrics.csv'),'method','metric')
    off=grouped(rows('offline.csv'),'method','mode')
    assert len(lab)==13581
    decisions=by(rows('decisions.csv'),'method')
    marks=[]; additions=[]; mstat=[]
    for key,L in sorted(decisions.items()):
        m=key[0]
        assert len(L)==len(set(r['prefix_sha'] for r in L))==124
        for mode,field in [('top45','top45'),('threshold','free_action')]:
            ref={r['prefix_sha'] for r in decisions['OF1',] if r[field]=='1'}
            actual={r['prefix_sha'] for r in L if r[field]=='1'}
            good={r['prefix_sha'] for r in L if lab[r['prefix_sha']]==3}
            a=off[m,mode]
            assert len(actual)==int(a['go']) and len(actual & good)==int(a['hits'])
            assert len(good)==47 and len(good-actual)==int(a['missed'])
            changes=dict(recovered=len((actual-ref)&good),lost=len((ref-actual)&good))
            if mode=='top45':
                assert changes==dict(recovered=int(a['rescued']),lost=int(a['lost']))
            additions.append(dict(method=m,mode=mode,additions=len(actual),hits=len(actual & good),
                        **changes,**{f'wrong_L{j}':sum(lab[h]==j for h in actual-good) for j in (0,1,2)}))
        if m=='OF1':continue
        r=meta.get((m,'r3'))
        hits=int(off[m,'top45']['hits'])
        a=off[m,'threshold']
        marks.append(dict(method=m,top45_hits=hits,at_least_29=int(hits>=29),r3_auc=r['auc'] if r else '',
            r3_at_least_0600=int(float(r['auc'])>=.600) if r else '',threshold_free_tps=a['free_tps'],
            pct_vs_prior_P2=a['vsP2'],gain_above_3pct_P2=int(float(a['vsP2'])>3),
            pct_vs_prior_OF1=a['vsOF1'],gain_above_3pct_OF1=int(float(a['vsOF1'])>3)))
    dump('threshold_flags.csv',marks)
    dump('policy_transitions.csv',additions)
    scores=defaultdict(list)
    with gzip.open(D/'oof.jsonl.gz','rt') as f:
        next(f)
        for s in f:
            m,k,pos,h,p,g,t,s2,r3=json.loads(s)
            if m in ('LC_H4','LC_C0','OF1'):
                L=lab[h]
                for metric,y,q in [('s2',int(L>=2),s2),('r3',int(L==3),r3),('s3',int(L==3),p),('s3_given2',int(L==3),p)]:
                    if q is None or (metric in ('r3','s3_given2') and L<2):continue
                    scores[m,metric].append((keys.index(k),int(info[k]['fold']),y,q))
    stats={}; contrast=[]
    for (m,metric),data in sorted(scores.items()):
        idx,fold,y,p=np.array(data).T
        u=np.zeros((16,16));v=np.zeros((16,16))
        for i in range(16):
            pos=p[(idx==i)&(y==1)]
            for j in range(16):
                neg=np.sort(p[(idx==j)&(y==0)])
                u[i,j]=sum(np.searchsorted(neg,pos,s).sum() for s in ('left','right'))*.5
                v[i,j]=len(pos)*len(neg)
        def quad(t):return ((W@t)*W).sum(1)
        dist=quad(u)/quad(v)
        cluster=np.bincount(idx.astype(int),weights=(p-y)**2)
        risk=(W@cluster)/(W@np.bincount(idx.astype(int)))
        t=meta[m,metric]
        point=u.sum()/v.sum()
        close(point,t['auc'])
        stats[m,metric]=(point,dist,float(t['brier']),risk)
        for j in range(-1,4):
            mask=(fold==j) if j>=0 else (idx>=0)
            mstat.append(dict(method=m,metric=metric,fold=j if j>=0 else 'pooled',
                    n=mask.sum(),base=y[mask].mean(),auc=auc(y[mask],p[mask]),brier=np.square(y[mask]-p[mask]).mean()))
    for (m,metric),(au,dist,br,risk) in stats.items():
        if m!='LC_H4':continue
        for c in ['LC_C0','OF1']:
            if (c,metric) not in stats: continue
            au0,dist0,br0,risk0=stats[c,metric]
            for tag,value,spread in [('AUROC',au-au0,dist-dist0),('Brier',br-br0,risk-risk0)]:
                contrast.append(dict(method=m,control=c,metric=metric,statistic=tag,delta=value,**estimates(spread)))
                if (c,metric,tag)==('LC_C0','r3','AUROC'):
                    h=load('head_ci.json')
                    close(h['difference'],value)
                    assert np.allclose(h['CI95'],np.percentile(spread,[2.5,97.5]),atol=1e-9,rtol=0.)
    dump('prediction_by_fold.csv',mstat);dump('prediction_contrasts.csv',contrast)
    return dict(scores=len(scores),diagnostic_flags=len(marks),top45_ge29=sum(x['at_least_29'] for x in marks),
                r3_ge060=sum(x['r3_at_least_0600'] or 0 for x in marks),above3_P2=sum(x['gain_above_3pct_P2'] for x in marks))
def raw_check(g,schedule,base):
    data=rows(base+g+'_cases.csv')
    group=by(data,'block','method')
    plans_map={z.get('task_id','aa-'+z['seq']):z for z in rows(plans/schedule)}
    assert len(set(r['task_id'] for r in data))==len(data)==len(plans_map)
    for r in data:
        a=plans_map[r['task_id']]
        for label in ('key','entropy','fold','slot','block','session','pos','prefix_sha'):
            if label in a:assert a[label]==r[label]
        assert a.get('arm_label',a.get('method'))==r['method']
        assert a.get('dispatch_method',a.get('method'))==r['dispatch']
        assert r['rep']==a.get('rep',a.get('pass_id'))
        if g!='replay':
            assert int(r['n'])-1==int(r['N']) and r['a1']=='True'
            assert int(r['total'])-int(r['ttft'])==int(r['ns'])
            assert r['input_sha']==info[r['key']]['ling_sha256']
        assert int(r['ns'])>0 and int(r['rounds'])>0
    if g=='aa':group['AA','P2pool']=group['AA','A']+group['AA','B']
    matrix=grouped(rows(base+g+'_matrix.csv'),'block','method')
    assert group.keys()==matrix.keys()
    bs={}
    for k,u in group.items():
        summary=matrix[k]
        assert total(u,'ns')==int(summary['ns']) and total(u,'N')==int(summary['N'])
        close(rates(u),summary['tps'])
        close(total(u,'ns')/total(u,'rounds')/1e6,summary['ms'])
        close(total(u,'N')/total(u,'rounds'),summary['delivery'])
        q=by(u,'key')
        vals=W@np.array([[total(q[j,],'N'),total(q[j,],'ns')] for j in keys])
        bs[k]=vals[:,0]/vals[:,1]
    pairs=rows(base+g+'_paired.csv')
    for row in pairs:
        x=row['block'],row['method'];y=row['block'],row['control']
        close((rates(group[x])/rates(group[y])-1)*100,row['gain_pct'])
        gains=(bs[x]/bs[y]-1)*100
        for label,alpha in [('95',.025)]+([('_adj',.025/3)] if row['low_adj'] else []):
            l,h=np.quantile(gains,[alpha,1-alpha]);close(l,row['low'+label]);close(h,row['high'+label])
    return data,dict(rows=len(data),matrix=len(matrix),contrasts=len(pairs))
def closure():
    tasks=rows('tasks.csv')
    assert len(tasks)==len(set(x['id'] for x in tasks))==14672
    assert Counter(x['state'] for x in tasks)=={'sealed':14672}
    assert all(load('independent.json')[x]['ok'] for x in ['natural','replay','aa'])
    rep,rc=raw_check('replay','replay.csv','')
    nat,nc=raw_check('natural','natural.csv','')
    aa,ac=raw_check('aa','KDA_P32e_schedule.csv','aa/')
    for key,v in by(nat+aa,'key').items():
        assert len(set((r['output_sha'],r['n'],r['end']) for r in v))==1 and len(v)==80
    rates_aa=[]
    for label in ('session','slot','rep'):
        for group,q in sorted(by(aa,label).items()):
            u=by(q,'method')
            for x,y in [('B','A'),('C','pooled'),('D','pooled')]:
                left=u[x,];right=u[y,] if y=='A' else u['A',]+u['B',]
                callers=lambda v:set(r['key'] for r in v)
                rates_aa.append(dict(by=label,group=group[0],method=x,control=y,n=len(left),
                    tps=rates(left),base_tps=rates(right),gain_pct=100*(rates(left)/rates(right)-1),
                    identical_keys=int(callers(left)==callers(right))))
    dump('aa_by_session_or_slot.csv',rates_aa)
    budget=[];byblock=by(rep,'block')
    for (b,),q in byblock.items():
        f=by(q,'method')
        base={(r['method'],r['prefix_sha'],r['rep']):r for r in q if r['method'] in ('P2','P3')}
        for (m,),v in sorted(f.items()):
            if m in ['P2','P3']:continue
            v0=[base['P'+r['k'],r['prefix_sha'],r['rep']] for r in v]
            assert all(a['N']==z['N'] and int(a['ns'])-int(z['ns'])==int(a['delta_ns']) for a,z in zip(v,v0))
            cost=total(v,'delta_ns')/len(v)/1000
            row=dict(block=b,method=m,repeat_cases=len(v),matched_static_tps=rates(v0),
                measured_tps=rates(v),measured_cost_us=cost)
            for c in ['P2','OF1',b+'_C0']:
                allowed=(total(v,'N')*1e9/rates(f[c,])-total(v0,'ns'))/(1000*len(v))
                row[c+'_budget_us' if c in ('P2','OF1') else 'C0_budget_us']=allowed
            budget.append(row)
    dump('concurrent_budget.csv',budget)
    return dict(replay=rc,natural=nc,aa=ac,a1_unique_prompts=16)
if __name__=='__main__':
    report={'offline':predictive()}
    if '--finished' in sys.argv:report['closure']=closure()
    print(json.dumps(report,ensure_ascii=False))
    (O/'review.json').write_text(json.dumps(report,indent=2)+'\n')
