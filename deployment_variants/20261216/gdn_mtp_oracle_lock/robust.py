"""Recover forks without assigning L, evaluate group sensitivity, and check switching costs."""
from metrics import *
def sensitivity():
    result=[];switch=[];runtime=[];trend=[];totals=[];diagnosis=[];all_cases=[];pathways=[]
    legacy_map={(r['panel'],r['prefix'],r['method']):r for r in rows(Z/'extra_controls.csv')}
    saved={(r['prefix'],r['method']):r for r in rows(U/'analysis/p0-prefix.csv')}
    aux={(r['prefix'],r['method']):r for r in rows(R/'analysis/selection-controls.csv')}
    archive=rows(Z/'raw-clocks.csv.gz')
    by=defaultdict(dict)
    for z in archive:
        if z['panel']=='V3':by[z['prefix']][int(z['k']),int(z['repeat'])]=int(z['wall_ns'])*1e-9
    for gi,(panel,g,ix) in enumerate(groups(True)):
        sub=dict(panel=panel,group=g);n=A['n'][ix];t=A['t'][ix]
        strict=A['L'][ix]>=0
        v={name:collect([use(i,name) for i in ix],n,t) for name in Bs+['static']}
        for name in ['svip-opt','dloop-full','v2']:
            def lookup(i):
                h=A['prefix'][i]
                if A['L'][i]>=0 and panel=='V3':
                    r=saved[h,name];return Plan(int(r['k']),(),0.,float(r['predicted_cost_us'])*1e-6)
                if A['L'][i]>=0 and panel=='V4' and name!='v2':
                    r=aux[h,name];return Plan(int(r['k']),(),0.,float(r['charge']))
                r=legacy_map[panel,h,name]
                return Plan(int(r['k']),(),0.,float(r['fee']))
            v[name]=collect([lookup(i) for i in ix],n,t)
        for j,i in enumerate(ix):
            if strict[j]:continue
            for name,z in v.items():
                all_cases.append(dict(**sub,prefix=A['prefix'][i],reason=A['reason'][i],method=name,k=z['k'][j],N=z['N'][j],sec=z['sec'][j]))
        for k in range(1,16):v[f'Fixed-{k}']=dict(k=np.full(len(n),k),N=n[:,k-1],sec=t[:,k-1])
        for scope,select in [('strict',strict),('recoverable',np.ones(len(n),bool)),('added',~strict)]:
            pair=bootstrap(A['prompt_id'][ix][select],1960+gi)
            a=np.where(select)[0]
            opt,r=oracle(n[select],t[select])
            current={h:{k:z[k][select] for k in ['N','sec']} for h,z in v.items()}
            current['Oracle']=dict(N=n[a,opt],sec=t[a,opt])
            for name,z in current.items():
                result.append(dict(**sub,scope=scope,method=name,n=len(a),tok_s=rate(z['N'],z['sec']),**pair(z,current['B0'])))
        if panel=='V3':
            t3=np.array([[[by[h][k,r] for r in range(3)] for k in range(1,16)] for h in A['prefix'][ix]])
            assert np.allclose(t3.mean(2),t,rtol=0,atol=1e-12)
            for tag,tt in list(zip(['r0','r1','r2'],np.moveaxis(t3,2,0)))+[('median',np.median(t3,2))]:
                speed={}
                for name in Bs:
                    z=v[name];idx=np.arange(len(n)),z['k']-1
                    speed[name]=rate(z['N'][strict],(z['sec']-t[idx]+tt[idx])[strict])
                    trend.append(dict(**sub,method=name,timing=tag,tok_s=speed[name],gain_pct=ratio(speed[name],speed['B0'])))
        coh=ix[strict];m=A['L'][coh];t=t[strict];n=n[strict]
        paired=bootstrap(A['prompt_id'][coh],446+gi)
        p=[use(i) for i in coh];z=collect(p,n,t);orig=z['tok_s'];yy={}
        for rule in ('A2','A3','A6','A7'):
            yy[rule]=collect([ideal(books[g,A['fold'][i]],u,m[j],1)[rule] for j,(i,u) in enumerate(zip(coh,p))],n,t)
        for a,b in [('A3','A2'),('A7','A6')]:
            totals.append(dict(**sub,method=a,ref=b,**paired(yy[a],yy[b])))
        # Value of detecting the first invalid draft in the locked suffix only.
        pre=z['first_lock'];d=z['k'];length=d-pre
        for name,depth in [('fill_only',np.where(m>=pre,np.minimum(d,m+1),d)),('early_short_only',np.where(d>pre,np.maximum(d,m),d)),('lock_now_short_only',np.where(d==pre,np.maximum(d,m),d))]:
            tt=collect([replace(row,k=k) for row,k in zip(p,depth)],n,t)
            totals.append(dict(**sub,method=name,ref='B0',**paired(tt,z)))
        for tag in ['B2','B3','B4','B5','B6','B7']:
            a=v[tag];k=a['k'][strict];dt=a['sec'][strict]-z['sec'];dn=a['N'][strict]-z['N']
            act=d!=k
            rates=[rate(a['N'][strict],a['sec'][strict]-a['fee'][strict]),rate(a['N'][strict],a['sec'][strict])]
            diagnosis.append(dict(**sub,method=tag,n=len(k),changed=act.sum(),shortened=(d>k).sum(),extensions=(d<k).sum(),long_missed_saved=sum(np.maximum(0,m-d)[m>=8]-np.maximum(0,m-k)[m>=8]),no_benefit_extended=((d<k)&(dn==0)).sum(),net_tokens=sum(dn),net_ms=sum(dt)*1000,foregone_short=(dn<0).sum(),same_commit_short=((k<d)&(dn==0)).sum(),gain_raw=ratio(rate(a['N'][strict],a['T'][strict]),rate(z['N'],z['T'])),gain_zero=ratio(rates[0],rate(z['N'],z['sec']-z['fee'])),gain=ratio(rates[1],orig)))
        pathways.append(dict(**sub,n=len(m),mean_lock=pre.mean(),median_lock=np.median(pre),mean_fill=length.mean(),mean_fill_cond=mean(length[length>0]),fill_n=sum(length>0),still_n=sum((length>0)&(d<m)),already_bad=sum(m<pre),saved_us=1e6*np.mean((np.minimum(14,d)-pre)*books[g,0]['fee'][1]),save_vs_B2=1e6*(v['B2']['fee'][strict]-z['fee']).mean(),long_miss_n=sum((m>=8)&(m>d)),miss=sum(np.maximum(m-d,0)),long_miss=sum(np.maximum(m-d,0)[m>=8])))
    for g in G:
        paths=[f for d in ('finaldiag0','finaldiag1') for f in (U/'results'/d/'rounds').glob(f'*:{g}:*:v3:*.json') if 'warm' not in f.name]
        trial=[r for f in paths for r in read(f)]
        for r in trial:
            switch.append(dict(group=g,k=r['k'],checks=len(r['actions']),switch_us=r['switch_ns']/1e3,sync_wait_us=r['sync_ns']/1e3,width_changed=int(r['changed_width'])))
        for changed in [False,True]:
            sub=[r for r in trial if bool(r['changed_width'])==changed]
            if sub:runtime.append(dict(group=g,diagnostic='selector_changed' if changed else 'selector_same',n=len(sub),median_us=np.median([r['switch_ns']/1e3 for r in sub])))
        for kind in ['fused_observation','controller','controller_with_sync']:
            z=[r['gpu_us'] for r in read(U/f'results/parts0/parts/{g}.json')['trials'] if r['component']==kind]
            runtime.append(dict(group=g,diagnostic=kind,n=len(z),median_us=np.median(z)))
    for name,rr in [('sensitivity',result),('repeats',trend),('contrasts',totals),('mechanism',diagnosis),('locking',pathways),('probes',runtime)]:write(O/(name+'.csv'),rr)
    write(Z/'raw-switch.csv',switch);write(Z/'extra-prefix-strategies.csv',all_cases)
    print('sensitivity',len(result),'switch readings',len(switch),'extra rows',len(all_cases))
    for r in totals:
        if r['method']=='A3':print(r)
if __name__=='__main__':sensitivity()
