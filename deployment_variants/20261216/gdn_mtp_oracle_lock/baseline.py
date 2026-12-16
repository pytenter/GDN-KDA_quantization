from base import *
from policy import *
if PORTABLE:
    from archive_oracle import oracle
else:
    from scan_analysis import oracle
A=arrays(Z/'panel.npz')
D=arrays(Z/'policy.npz')
books={(g,f):read(Z/f'cache/{g}-{f}.json') for g in G for f in range(4)}
price={g:np.median([x['feature_ms'] for x in clock(g)['checks'] if x['b']==1 and x['method']=='utility'])*1.e-3 for g in G}
def use(i,method='B0'):
    g=A['group'][i];f=A['fold'][i];s=books[g,f]
    return run(method,s,D[dict(B1='forced',B2='early',static='static').get(method,'action')][i],D['best'][i],D['trigger'][i],price[g])
def groups(allrows=False):
    for panel in ('V3','V4'):
        for g in G:
            yield panel,g,np.where((A['panel']==panel)&(A['group']==g)&(allrows|(A['L']>=0)))[0]
def baseline():
    prior={(r['prefix'],r['method']):r for r in rows(U/'analysis/p0-prefix.csv')}
    v4={(r['prefix'],r['method']):r for r in rows(R/'analysis/selection-controls.csv')}
    alt={(r['panel'],r['prefix'],r['method']):r for r in rows(Z/'extra_controls.csv')}
    refit={(r['prefix'],r['method']):r for r in rows(Z/'prior_recomputed.csv')}
    ref3=rows(U/'report/development/07_intervals.csv')
    zero=rows(U/'report/development/price.csv')
    ref4=rows(R/'report/selection/T9.csv')
    diffs=[];checks=[];extra=[]
    for panel,g,ix in groups():
        key=dict(panel=panel,group=g)
        n=A['n'][ix];t=A['t'][ix];L=A['L'][ix]
        def add(name,N,T,reference=None):
            a=rate(N,T)
            r=reference
            checks.append(dict(**key,method=name,n=len(ix),prompts=len(set(A['key'][ix])),tokens=sum(N),seconds=sum(T),tok_s=a,archive=r,diff=a-r if r is not None else None))
            if r is not None:assert abs(a-r)<.00005,(checks[-1])
        m1=next(r for r in rows(R/'analysis/M1-reference.csv') if r['length']==g)
        r4={r['method']:float(r['tok_s']) for r in ref4 if r['group']==g}
        for k in range(1,16):
            name=f'Fixed-{k}'
            target=next(float(r['tok_s']) for r in rows(U/'analysis/fixed.csv') if r['group']==g and r['scope']=='strict' and int(r['k'])==k) if panel=='V3' else r4[name]
            add(name,n[:,k-1],t[:,k-1],target)
        opt,rho=oracle(n,t)
        ii=np.arange(len(ix))
        add('Oracle',n[ii,opt],t[ii,opt],float(m1['oracle_tps']) if panel=='V3' else r4['Oracle'])
        z=np.minimum(14,L)
        add('First-error',n[ii,z],t[ii,z],float(m1['stop_after_first_bad']) if panel=='V3' else None)
        for method,rule in [('V3','B0'),('forced','B1'),('noearly','B2'),('static','static')]:
            out=[use(i,rule) for i in ix]
            k=np.array([a.k-1 for a in out]); c=np.array([a.cost for a in out]);fee=np.array([a.fee for a in out])
            old={'static':cfg['chosen'][g]['controls']['static'],'V3':'adaptive'}.get(method,method)
            target=next(float(r['tok_s']) for r in ref3 if r['group']==g and r['mode']=='shared' and r['method']==old) if panel=='V3' else r4.get(method)
            add(method,n[ii,k],t[ii,k]+c,target)
            if method=='V3':
                z=next(float(r['tok_s']) for r in zero if r['group']==g and r['method']=='adaptive' and int(r['us'])==0)
                add('V3-zero',n[ii,k],t[ii,k]+c-fee,z if panel=='V3' else None)
        for name in ['dloop-full','svip-opt','v2']:
            if panel=='V4' and name=='v2':
                data=[alt[panel,h,name] for h in A['prefix'][ix]]
                target=None
            elif panel=='V4':
                data=[v4[h,name] for h in A['prefix'][ix]]
                target=r4[name]
            else:
                data=[prior[h,name] for h in A['prefix'][ix]]
                target=next(float(r['tok_s']) for r in rows(U/'report/development/loss-total.csv') if r['method']==name and r['group']==g)
            k=np.array([int(r['k'])-1 for r in data])
            cost=np.array([float(r['predicted_cost_us'])*1.e-6 if panel=='V3' else float(r['fee'] if name=='v2' else r['charge']) for r in data])
            add(name,n[ii,k],t[ii,k]+cost,target)
            if panel=='V3':
                other=[refit[h,name] for h in A['prefix'][ix]]
                other_k=np.array([int(r['k'])-1 for r in other])
                other_c=np.array([float(r['fee']) for r in other])
                add(name+'-local-refit',n[ii,other_k],t[ii,other_k]+other_c)
                for j in np.where((other_k!=k)|(np.abs(cost-other_c)>1e-8))[0]:
                    diffs.append(dict(**key,method=name,fold=data[j]['fold'],prefix=data[j]['prefix'],original_k=k[j]+1,refitted_k=other_k[j]+1,original_us=cost[j]*1e6,refitted_us=other_c[j]*1e6))
                for f in range(4):
                    sub=A['fold'][ix]==f
                    target=next(float(r['original']) for r in rows(U/'analysis/p0-reproduction.csv') if int(r['fold'])==f and r['method']==name and r['group']==g)
                    current=rate(n[ii,k][sub],(t[ii,k]+cost)[sub])
                    assert abs(target-current)<1.e-8
                    extra.append(dict(**key,method=name,fold=f,original=target,from_rows=current))
        print(panel,g,[(r['method'],round(r['tok_s'],4)) for r in checks if r['group']==g and r['panel']==panel and not r['method'].startswith('Fixed')])
    write(O/'P0.csv',checks);write(O/'P0-fold-check.csv',extra)
    if diffs:write(O/'V2-refit-differences.csv',diffs)
    print('P0 verified',sum(r['archive'] is not None for r in checks),'references',len(diffs),'local refit divergences')
if __name__=='__main__':baseline()
