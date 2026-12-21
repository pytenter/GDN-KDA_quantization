"""Read-only cross-check of both RTX 4090 runs. No weights or GPU required."""
import csv, json, sys, statistics as st, itertools, math, hashlib
from pathlib import Path
from collections import defaultdict, Counter

def read(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def check(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)

def audit(old, new, reference):
    for path in old,new:
        for line in (path/'CHECKSUMS.sha256').read_text().splitlines():
            h,name=line.split(None,1)
            assert hashlib.sha256((path/name).read_bytes()).hexdigest()==h, name
    base={x['key']:x for x in read(reference) if x['arm']=='A1' and x['repeat']=='1'}
    assert len(base)==32
    speed=read(old/'speed_requests.csv')
    assert len({(r['key'],r['arm'],r['k'],r['rep']) for r in speed})==len(speed)==960
    for r in speed:
        q=base[r['key']]
        assert (q['input_sha'],q['output_sha'],q['n'],q['end'])==(r['input_sha'],r['output_sha'],r['length'],r['reason'])
        assert int(r['length'])==int(r['decode_n'])+1
        assert int(r['total_ns'])==int(r['decode_ns'])+int(r['ttft_ns'])
    summaries=read(old/'speed_summary.csv')
    assert len(summaries)==20
    for cell in summaries:
        g=[r for r in speed if all(r[k]==cell[k] for k in ('arm','band','k'))]
        vals=defaultdict(list)
        for rep in ['1','2','3']:
            block=[r for r in g if r['rep']==rep]
            assert len(block)==16
            total=lambda k:sum(int(r[k]) for r in block)
            vals['decode_tps'].append(1e9*total('decode_n')/total('decode_ns'))
            vals['end_to_end_tps'].append(1e9*total('length')/total('total_ns'))
            vals['N'].append(total('decode_n')/total('rounds'))
        for k,v in vals.items():
            for suffix,fn in [('',st.median),('_min',min),('_max',max)]:
                check(cell[k+suffix],fn(v))
    def quality(path,arm):
        return {(r['key'],r['anchor'],r['prefix_sha']):(r['candidate_sha'],int(r['L15'])) for r in read(path/'native_scores.csv') if r['arm']==arm}
    assert len(quality(old,'R4'))==246 and quality(old,'R4')==quality(new,'old_R4')
    natural=read(new/'natural.csv')
    requests=read(new/'requests.csv')
    assert len(requests)==len(natural)==1440
    assert Counter(r['block'] for r in requests)=={str(k):32 for k in range(1,46)}
    assert Counter(tuple(x[k] for k in natural[0]) for x in requests)==Counter(tuple(x.values()) for x in natural)
    assert all(int(r['total_ns'])==int(r['decode_ns'])+int(r['ttft_ns']) and int(r['proposal'])==int(r['k'])*int(r['rounds']) for r in requests)
    short=read(new/'short_chain.csv')
    assert len(short)==279 and all(int(r['equals_k15_prefix'])==int(r['L_equal'])==1 for r in short)
    print('PASS 960 + 1440 requests, 279 early stops, 246 matching old R4 chains')
    branches=read(old/'offline_branches.csv')
    assert len(branches)==2*246*15
    stats=read(old/'offline_summary.csv')
    for arm,band in itertools.product(['A','R4'],['8K','32K']):
        groups=defaultdict(dict)
        L={(key,a):n for (key,a,_),(_,n) in quality(old,arm).items()}
        for r in branches:
            if (r['arm'],r['band'])!=(arm,band):continue
            idx=r['key'],r['anchor']
            k=int(r['k'])
            times=[float(r['wall'+str(i)]) for i in range(1,4)]
            dt=st.median(times)
            check(dt,r['wall_med_ms'])
            assert int(r['N'])==min(L[idx],k)+1 and dt>0
            groups[idx][k]=(int(r['N']),dt,int(r['selected']))
        assert len(groups)==(127 if band=='8K' else 119)
        assert all(set(g)==set(range(1,16)) for g in groups.values())
        def rate(pairs):
            t=list(pairs)
            return sum(q[0] for q in t)/sum(q[1] for q in t)
        rates={k:rate(g[k] for g in groups.values()) for k in range(1,16)}
        top=max(rates.values())
        actual=rate(g[g[1][2]] for g in groups.values())
        measured={r['method']:r for r in stats if (r['arm'],r['band'])==(arm,band)}
        check(actual/top,measured['frozen_C5-11']['ratio_vs_fixed15'])
        for limit in [5,15]:
            # Bisection over possible whole-panel throughput.
            lo,hi=0.,max(q[0]/q[1] for g in groups.values() for q in g.values())+1
            for _ in range(70):
                mid=(lo+hi)*.5
                score=sum(max(g[k][0]-mid*g[k][1] for k in range(1,limit+1)) for g in groups.values())
                if score>0:lo=mid
                else:hi=mid
            check(lo/top,measured['oracle_1to'+str(limit)]['ratio_vs_fixed15'])
        print('PASS',arm,band,'selected',dict(Counter(g[1][2] for g in groups.values())),'vs best fixed %.3f%%'%((actual/top-1)*100))

if __name__=='__main__':
    import argparse
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--reference", type=Path, default=Path(__file__).resolve().parent/"fixed/natural.csv")
    args=p.parse_args()
    audit(args.old, args.new, args.reference)
