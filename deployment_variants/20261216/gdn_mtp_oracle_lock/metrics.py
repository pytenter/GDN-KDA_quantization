"""Paired prompt-level inference and physical ledgers. No per-row rate averaging."""
from baseline import *
Bs=['B'+str(j) for j in range(8)]
def pct(x):return np.mean(x)*100 if len(x) else None
def ratio(x,y):return 100*(x/y-1)
def safe(x,y):return x/y if y else None
def pathrow(s):return ' '.join(map(str,s))
def holm(lines):
    group=sorted(lines,key=lambda r:r['p'])
    top=0.
    for i,r in enumerate(group):
        top=max(top,min(1.,r['p']*(len(group)-i)))
        r['holm']=top
def binof(k,levels):
    return next(name for stop,name in levels if k<=stop)
STRATA=[(0,'0'),(2,'1-2'),(4,'3-4'),(7,'5-7'),(11,'8-11'),(14,'12-14'),(15,'15+')]
LOCK=[(1,'1'),(2,'2'),(3,'3'),(5,'4-5'),(7,'6-7'),(11,'8-11'),(14,'12-14')]
def bootstrap(ids,seed):
    keys,s=np.unique(ids,return_inverse=True)
    n=len(keys);gen=np.random.default_rng(seed)
    weights=gen.multinomial(n,np.full(n,1/n),size=protocol['resamples']).astype(float)
    mask=gen.integers(2,size=weights.shape).astype(float)
    def sums(x):return np.bincount(s,weights=x,minlength=n)
    def paired(x,y):
        xn,xt,yn,yt=map(sums,[x['N'],x['sec'],y['N'],y['sec']])
        diff=ratio(rate(xn,xt),rate(yn,yt))
        boot=ratio((weights@xn)/(weights@xt),(weights@yn)/(weights@yt))
        lo,hi=np.quantile(boot,[.025,.975])
        an=xn.sum()+mask@(yn-xn);at=xt.sum()+mask@(yt-xt)
        bn=xn.sum()+yn.sum()-an;bt=xt.sum()+yt.sum()-at
        logstat=abs(np.log(rate(xn,xt)/rate(yn,yt)))
        p=(1+(abs(np.log((an/at)/(bn/bt)))>=logstat-1.e-12).sum())/(len(mask)+1)
        q=ratio(xn/xt,yn/yt)
        return dict(prompts=n,wins=int((q>1e-10).sum()),ties=int((np.abs(q)<1.e-10).sum()),median_pct=np.median(q),gain_pct=diff,lo=lo,hi=hi,p=p)
    return paired
def collect(plans,n,t):
    cols={k:np.array([getattr(p,k) for p in plans]) for k in ['k','split','fee','monitor','monitors','checks','shortened','added','first_lock','original']}
    idx=np.arange(len(n)),cols['k']-1
    cols['N']=n[idx];cols['T']=t[idx]
    cols['sec']=cols['T']+cols['split']+cols['fee']+cols['monitor']
    assert (cols['sec']>0).all() and (cols['N']<=cols['k']+1).all()
    cols['tok_s']=rate(cols['N'],cols['sec'])
    return cols
def ask(i,name):
    return use(i,name)
def classify(k,L,m,vis):
    if k<L:return 'short'
    if k==L:return 'exact'
    if L>=m:return 'fill'
    if L+1 not in vis:return 'skipped'
    return 'observed'
def core(z,L):
    k=z['k']
    return dict(tok_s=z['tok_s'],total_N=z['N'].sum(),seconds=z['sec'].sum(),k=k.mean(),N=z['N'].mean(),ms=1e3*z['sec'].mean(),checks=z['checks'].mean(),fee_us=z['fee'].mean()*1e6,split_us=z['split'].mean()*1e6,monitor_us=z['monitor'].mean()*1e6,waste=np.maximum(0,k-L).mean(),after_error=np.maximum(k-L-1,0).mean(),miss=np.maximum(0,L-k).mean())
def main():
    tables=defaultdict(list);prefixrows=[];actions=[];permethod=[];paired=[];primary=[];sens=[];abrupt=[]
    probs=np.load(Z/'survival.npy')
    for gi,(panel,g,I) in enumerate(groups()):
        n=A['n'][I];t=A['t'][I];L=A['L'][I];size=len(I)
        base=dict(panel=panel,group=g)
        common=dict(**base,prefixes=size)
        oracle0,speed=oracle(n,t)
        localrho=np.array([books[g,f]['rho'] for f in A['fold'][I]])
        util=n-localrho[:,None]*t;ok=util.argmax(1)
        V=defaultdict(list)
        for j,i in enumerate(I):
            s=books[g,A['fold'][i]]
            for name in Bs:V[name].append(ask(i,name))
            v=V['B0'][-1]
            for k,z in ideal(s,v,L[j],oracle0[j]+1).items():V[k].append(z)
            V['static'].append(use(i,'static'))
            if oracle0[j]+1!=max(1,L[j]):
                abrupt.append(dict(**base,prefix=A['prefix'][i],k=oracle0[j]+1,L=L[j],raw_ms=1000*t[j,oracle0[j]],naive_ms=1000*t[j,max(0,L[j]-1)],N=n[j,oracle0[j]],naive_N=n[j,max(0,L[j]-1)],rho=speed))
        M={method:collect(z,n,t) for method,z in V.items()}
        q=M['B0'];b=q['tok_s'];k=q['k'];m=q['first_lock'];vis=[p.visits for p in V['B0']]
        assert np.isclose(speed,M['A9']['tok_s'])
        net=q['N']-localrho*q['sec']
        regret=util[np.arange(size),oracle0]-net
        local_regret=util.max(1)-net
        first=L+1
        saved=q['fee']*0.
        for j,i in enumerate(I):
            s=books[g,A['fold'][i]]
            saved[j]=(min(14,k[j])-m[j])*s['fee'][1]
        ending=np.array([classify(u,v,w,r) for u,v,w,r in zip(k,L,m,vis)])
        types={'short':k<L,'exact':k==L,'over':k>L,'after_error':k>L+1,'over_one':k==L+1,'long8':L>=8,'long12':L>=12,'long15':L==15,'locked_early':m<k,'still_accepts':(m<k)&(k<L),'skipped':ending=='skipped','fill':ending=='fill','observed':ending=='observed','locked_wrong':L<m,'wrong_while_continuing':(L<m)&(first<m),'cap':k==15}
        for kind,sel in types.items():
            tables['events'].append(dict(**common,kind=kind,n=sum(sel),pct=pct(sel),of_over_pct=100*sum(sel)/sum(k>L) if kind in ('skipped','fill','observed') else None,regret=regret[sel].sum(),share=regret[sel].sum()/sum(regret)*100,mean_waste=mean(np.maximum(k[sel]-L[sel],0)),mean_miss=mean(np.maximum(L[sel]-k[sel],0))))
        assert (ending=='skipped').sum()+(ending=='observed').sum()+(ending=='fill').sum()==sum(k>L)
        for j,i in enumerate(I):
            u=dict(**base,prompt_id=A['prompt_id'][i],key=A['key'][i],prefix_id=A['prefix'][i],fold=A['fold'][i],context_length=A['ctx'][i])
            row=dict(**u,lock=m[j],k=k[j],L=L[j],right_censored=int(L[j]==15),N=q['N'][j],base_s=q['T'][j],split_s=q['split'][j],fee_s=q['fee'][j],seconds=q['sec'][j],rho=localrho[j],oracle_k=oracle0[j]+1,local_opt_k=ok[j]+1,regret=regret[j],local_regret=local_regret[j],error=ending[j],checks=len(vis[j]),post_lock_saved_us=saved[j]*1e6,action_path=pathrow(D['action'][i,list(vis[j])]))
            prefixrows.append(row)
            for h in vis[j]:
                x=A['x'][i,h-1];a=D['action'][i,h];c1,c2=D['gains'][i,h]
                actions.append(dict(**row,m=h,p1=x[0],p2=x[1],prob_gap=x[2],margin=x[3],entropy=x[4],logp=x[6],logp_cum=sum(A['x'][i,:h,6]),survival=' '.join('%.9g'%x for x in probs[i,h-1]),best_lock=D['best'][i,h],gain_1=None if np.isnan(c1) else c1,gain_2=None if np.isnan(c2) else c2,action=('LOCK' if a>0 else 'CONTINUE')+f'({abs(a)})'))
            for name,z in M.items():
                p=V[name][j]
                permethod.append(dict(**u,method=name,L=L[j],k=p.k,N=z['N'][j],base_s=z['T'][j],sec=z['sec'][j],split_s=p.split,fee_s=p.fee,monitor_s=p.monitor,checks=p.checks,nontrigger=p.monitors,visits=pathrow(p.visits),added=p.added,shortened=p.shortened))
        for v,levels,out in [(L,STRATA,'table2'),(m,LOCK,'table3')]:
            for _,label in levels:
                sel=np.array([binof(z,levels)==label for z in v])
                r=dict(**base,bin=label,n=sel.sum(),pct=pct(sel))
                if sel.any():
                    l=L[sel];d=k[sel];h=m[sel]
                    r.update(k=d.mean(),L=l.mean(),N=q['N'][sel].mean(),early_pct=pct(d<l),over_pct=pct(d>l),waste=np.maximum(d-l,0).mean(),after_error=np.maximum(d-l-1,0).mean(),miss=np.maximum(l-d,0).mean(),utility_loss=regret[sel].sum(),loss_share_pct=100*regret[sel].sum()/regret.sum(),mean_loss=regret[sel].mean(),train_opt_loss=local_regret[sel].sum())
                    if out=='table3':
                        r.update(fill=(d-h).mean(),already_wrong_pct=pct(l<h),first_in_fill_pct=pct((l>=h)&(l<d)),skipped_pct=pct(ending[sel]=='skipped'),saved_us=1e6*saved[sel].mean(),vs_noearly_us=1e6*(M['B2']['fee'][sel]-q['fee'][sel]).mean())
                tables[out].append(r)
        tables['table3'].append(dict(**base,bin='no-lock',n=int((m==0).sum()),pct=pct(m==0)))
        comp=bootstrap(A['prompt_id'][I],446+gi)
        for name,z in M.items():
            for ref in (['B0','B1','B2'] if name in Bs else ['B0']):
                if name==ref:continue
                r=dict(**common,method=name,ref=ref,**comp(z,M[ref]))
                paired.append(r)
                if panel=='V3' and name in Bs and ref=='B0':primary.append(r)
            if name.startswith('A'):
                tables['table1'].append(dict(**common,method=name,**core(z,L),gain_pct=ratio(z['tok_s'],b),closed_pct=100*(z['tok_s']-b)/(speed-b)))
            if name not in Bs:continue
            add=z['added']>0
            failed=add&(z['N']==q['N'])
            lost=(z['sec']-q['sec'])*1e3
            tables['table4'].append(dict(**common,method=name,**core(z,L),vs_v3=ratio(z['tok_s'],b),vs_forced=ratio(z['tok_s'],M['B1']['tok_s']),vs_noearly=ratio(z['tok_s'],M['B2']['tok_s']),interrupt_pct=pct(z['shortened']>0),extend_pct=pct(add),added=z['added'].mean(),added_cond=mean(z['added'][add]),wrong_n=failed.sum(),wrong_total_ms=sum(lost[failed]),wrong_mean_ms=mean(lost[failed]),wrong_raw_ms=1e3*sum((z['T']-q['T'])[failed]),keep8=pct(z['k'][L>=8]>=8),keep12=pct(z['k'][L>=12]>=12),keep15=pct(z['k'][L>=15]>=15)))
            free=z['sec']-z['fee']
            for us in protocol['prices_us']:
                tables['cost_curve'].append(dict(**common,method=name,us=us,tok_s=rate(z['N'],free+us*1.e-6*z['checks'])))
            heads={}
            for ref in ['B0','B1','B2','static']:
                head=(z['N'].sum()/M[ref]['tok_s']-sum(z['sec']))*1e6
                dc=z['checks'].sum()-M[ref]['checks'].sum()
                heads.update({ref+'_us_round':head/size,ref+'_us_check':head/z['checks'].sum(),ref+'_us_extra':head/dc if dc>0 else None})
            tables['table5'].append(dict(**common,method=name,zero=rate(z['N'],free),bare=rate(z['N'],z['T']),current=z['tok_s'],gain_pct=ratio(z['tok_s'],b),checks=z['checks'].mean(),extra=(z['checks']-q['checks']).mean(),**heads,nontrigger=z['monitors'].mean(),full_monitor=rate(z['N'],z['sec']-z['monitor']+z['monitors']*books[g,0]['fee'][1]),gpu_gate='check CI' if z['tok_s']>1.03*b else 'no'))
        print(panel,g,'oracle mismatch',sum(oracle0+1!=np.maximum(1,L)), 'loss',sum(regret),'rho* opt shifts',sum(oracle0!=ok))
        print([(j,round(v['tok_s'],3)) for j,v in M.items() if j in Bs or j in ['A2','A3','A6','A7','A8','A9','A4-8']])
    assert len(primary)==14
    holm(primary)
    for r in paired:r['family']='main14' if 'holm' in r else 'descriptive'
    for name,rr in tables.items():write(O/(name+'.csv'),rr)
    write(O/'paired.csv',paired);write(Z/'prefixes.csv',prefixrows);write(Z/'actions.csv.gz',actions)
    write(Z/'counterfactuals.csv.gz',permethod)
    if abrupt:write(O/'oracle_mismatch.csv',abrupt)
    dump(Z/'counts.json',dict(rows=len(permethod),actions=len(actions),prefixes=len(prefixrows),holm=len(primary),mismatch=len(abrupt)))
if __name__=='__main__':main()
