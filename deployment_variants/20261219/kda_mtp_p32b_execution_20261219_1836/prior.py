"""Rebuild controller overhead directly from qualified raw trials, check all joins."""
import sys, numpy as np
from collections import defaultdict
from shared import *
def prior(d,o):
    live=rows(d/'live_preset.csv');q=rows(d/'choices.csv')
    by={(r['prefix_sha'],r['policy']):r for r in q}
    raw={}
    for r in stream(d/'branch_branches.jsonl.gz'):
        for a in r['branches']:
            if a['kind'] not in ('live','preset'):continue
            k=r['prefix_sha'],a['policy'],str(a['rep']),a['kind']
            assert k not in raw;raw[k]=a
    groups=defaultdict(list)
    for r in live:
        i=(r['prefix_sha'],r['policy']);j=i+(r['rep'],)
        a,b=[raw.pop(j+(s,)) for s in ('live','preset')]
        assert a['raw_hash']==b['raw_hash'] and a['k']==b['k']==int(r['k'])==int(by[i]['k'])
        assert a['wall_ns']==int(r['live_ns']) and b['wall_ns']==int(r['preset_ns'])
        groups[i].append((a['wall_ns']-b['wall_ns'])/1000)
    assert len(live)==10584 and len(by)==len(groups)==3528
    agg=defaultdict(list);mix=defaultdict(lambda:defaultdict(list))
    for i,v in groups.items():
        assert len(v)==3
        r=by[i];b,p,k=r['band'],i[1],int(r['k']);val=np.mean(v)
        assert abs(val-float(r['delta_us']))<1e-7
        agg[b,p,k].append(val);agg[b,p,0].append(val)
        if p.startswith('E'):mix[b,i[0]][k].append(val)
    result=[];div=[]
    for (b,p,k),x in sorted(agg.items()):
        tot=agg[b,p,0]
        result.append(dict(band=b,policy=p,k=k or 'all',starts=len(x),mean_us=np.mean(x),median_us=np.median(x),p95_us=np.percentile(x,95),share_pct=100*sum(x)/sum(tot)))
        if b=='32K' and p in ['EF0','EF1','EF2','EF3']:print(p,k,len(x),*[round(z,3) for z in (np.mean(x),np.median(x),np.percentile(x,95),100*sum(x)/sum(tot))])
    for (b,key),a in mix.items():
        if len(a)==2:
            x,y=a[2],a[3]
            div.append(dict(band=b,prefix_sha=key,k2=len(x),k3=len(y),m2=np.mean(x),m3=np.mean(y),larger=int(np.mean(x)>np.mean(y)),complete_separation=int(min(x)>max(y))))
    for b in ('8K','32K'):
        s=[x for x in div if x['band']==b];print('mixed',b,len(s),sum(t['larger'] for t in s),sum(t['complete_separation'] for t in s))
    write(o/'T2_previous.csv',result);write(o/'previous_mixed.csv',div)
    for r in rows(d/'T7_pairs.csv'):
        if r['policy'] in ('DF0','DF2','EF1','EF2','P2','Native2','OLD','O123'):
            assert abs(1000*float(r['N'])/float(r['net_wall_ms'])-float(r['rate_net']))<1e-8
            print(r['band'],r['policy'],round(float(r['rate_net']),3))
if __name__=='__main__':prior(*map(Path,sys.argv[1:]))
