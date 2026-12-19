"""Matched differences between controllers and fixed references. Same 10k prompt draws."""
from cost import *
from collections import defaultdict

def effects(d):
    meta=rows(d/'inputs.csv')
    _,all_z=observations(d)
    choices=defaultdict(dict)
    for r in rows(d/'choices.csv'):
        choices[r['policy']][r['prefix_sha']]=r
    raw=rows(d/'live_preset.csv')
    u=defaultdict(list)
    for r in raw:u[r['policy'],r['prefix_sha']].append(int(r['live_ns'])/1e6)
    base=read(d/'models.json')
    fine=read(d/'short.json')
    full=[];pairs=[];support=[];inc=[]
    for band in BANDS:
        z=[x for x in all_z if x['band']==band and x['strict']]
        bt=Boot(meta,band);idx=bt.indexes(z)
        n,t=matrices(z)
        for f in range(4):
            m=base[str(f)]['cost'][band];c=fine[str(f)]['cost'][band]
            ms=(m['seconds'][1]-m['seconds'][0])*1000
            inc.append(dict(band=band,fold=f,old_slope_ms=ms,original_price=ms*m['rho']/1000,old_slope_at_new_rho=ms*c['rho']/1000,
                measured12_ms=c['delta12'],measured23_ms=c['delta23'],new_q2=c['q2'],new_q3=c['q3']))
        def info(N,T):return (1000*N.sum()/T.sum(),1000*bt.dist(idx,N,T))
        arms={}
        for key,k in [('Native2',0),('P1',1),('P2',2),('P3',3)]:
            arms[key]=(n[:,k],t[:,k],np.zeros(len(z)),t[:,k])
        for arm,rr in choices.items():
            if z[0]['prefix_sha'] not in rr:continue
            rs=[rr[x['prefix_sha']] for x in z]
            live=np.array([np.mean(u[arm,x['prefix_sha']]) for x in z])
            N=np.array([int(x['N']) for x in rs])
            T=np.array([float(x['ms0']) for x in rs])
            fees=np.array([float(x['delta_us'])/1000 for x in rs])
            arms[arm]=(N,T,fees,live)
        measures={}
        for arm,(N,T,fees,live) in arms.items():
            measures[arm]=info(N,T),info(N,T+fees)
            if arm in choices:
                support.append(dict(band=band,policy=arm,starts=len(z),delivered=3*N.sum(),wall_s=3*live.sum()/1000,
                                    observed_live_tok_s=1000*N.sum()/live.sum(),preset_same_tok_s=1000*N.sum()/(live-fees).sum(),fee_us=1000*fees.mean()))
            for j,key in enumerate(bt.keys):
                keep=idx==j
                if not keep.any():continue
                total=lambda x:x[keep].sum()
                full.append(dict(band=band,key=key,policy=arm,n=int(keep.sum()),N=total(N),base_ms=total(T),fee_ms=total(fees),
                        zero_rate=1000*total(N)/total(T),net_rate=1000*total(N)/total(T+fees),
                        gain_pct=100*(total(N)*total(t[:,2])/total(T+fees)/total(n[:,2])-1)))
        def pair(a,b):
            r={'band':band,'candidate':a,'base':b}
            for name,(p,h),(v,w) in zip(('zero','net'),measures[a],measures[b]):
                lo,hi=ci(100*(h/w-1))
                r.update({name:100*(p/v-1),name+'_lo':lo,name+'_hi':hi})
            delta=1000*(arms[a][2]-arms[b][2])
            lo,hi=ci(bt.dist(idx,delta,np.ones(len(z))))
            pairs.append(dict(**r,delta_us=delta.mean(),delta_lo=lo,delta_hi=hi))
        for a,b in [('P2','Native2'),('DF2','OLD'),('EF2','OLD'),('EF2','DF2')]:pair(a,b)
        for tag in ('D','E'):
            if tag=='E':pair('EF1','EF0')
            pair(tag+'F2',tag+('F1' if tag=='E' else 'F0'))
            for f in ('H','M','G','F3'):pair(tag+f,tag+'F2')
    for f,rr in [('by_prompt',full),('policy_contrasts',pairs),('paired_support',support),('price_comparison',inc)]:write(d/(f+'.csv'),rr)
if __name__=='__main__':effects(Path(sys.argv[1]))
