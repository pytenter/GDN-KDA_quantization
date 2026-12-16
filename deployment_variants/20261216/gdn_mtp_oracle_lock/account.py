"""Exact additive utility ledger, plus an extra check on the V2 training/decision discrepancy."""
from metrics import *
def run_extra():
    partition=[]; accounting=[];measured=[];totals=[]
    for panel,g,I in groups():
        n=A['n'][I];t=A['t'][I];L=A['L'][I];op,_=oracle(n,t)
        z=collect([use(i) for i in I],n,t)
        k=z['k'];w=np.arange(len(I));rho=np.array([books[g,f]['rho'] for f in A['fold'][I]])
        star=n[w,op]-rho*t[w,op];before=z['N']-rho*z['T']
        js=np.minimum(L+1,k)-1
        cut=n[w,js]-rho*t[w,js]
        over=(k>L);short=(k<L)
        total=star-(z['N']-rho*z['sec'])
        terms={'miss':(star-before)*short,'post_first':(cut-before)*over,'first':(star-cut)*over,'equal':(star-before)*(k==L),'fee':rho*z['fee'],'segments':rho*z['split']}
        assert np.allclose(sum(terms.values()),total,atol=1e-9)
        for name,q in terms.items():partition.append(dict(panel=panel,group=g,term=name,loss=q.sum(),pct=100*q.sum()/total.sum(),mean=q.mean(),total=total.sum()))
        for variant in Bs:
            r=collect([use(i,variant) for i in I],n,t)
            budget=r['N'].sum()/z['tok_s']-r['sec'].sum()
            extra=(r['checks']-z['checks']).sum()
            head=r['N'].sum()/(z['tok_s']*1.03)-r['sec'].sum()
            accounting.append(dict(panel=panel,group=g,method=variant,hidden_us_per_round=1e6*budget/len(k),hidden_us_per_check=1e6*budget/r['checks'].sum(),hidden_us_per_additional_check=1e6*budget/extra if extra>0 else None,headroom_for_3pct_us_round=1e6*head/len(k),headroom_for_3pct_us_check=1e6*head/r['checks'].sum(),tokens_per_round_needed_for_3pct=(1.03*z['tok_s']*r['sec'].sum()-r['N'].sum())/len(k),gain_no_monitor=ratio(rate(r['N'],r['sec']-r['monitor']),z['tok_s']),gain_full_monitor=ratio(rate(r['N'],r['sec']-r['monitor']+r['monitors']*books[g,0]['fee'][1]),z['tok_s'])))
    # Count depth and charge differences separately for the older MLP baseline.
    import graph_costs
    diff=rows(O/'V2-refit-differences.csv')
    for g in G:
        s=[r for r in diff if r['group']==g]
        print(g,'V2 divergent depth',sum(x['original_k']!=x['refitted_k'] for x in s),'of',len(s))
    write(O/'utility_partition.csv',partition);write(O/'headroom.csv',accounting)
if __name__=='__main__':run_extra()
