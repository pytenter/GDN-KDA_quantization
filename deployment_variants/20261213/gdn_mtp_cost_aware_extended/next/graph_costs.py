"""Measure real proposal graph sections on live development prompts only."""
from time import perf_counter_ns
from statistics import median
from random import Random
from plan import write

def collect(seg,rules,group,seed,path):
    import torch
    M=seg.depth
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():return
    def reset():
        seg.start(seed)
        seg.stage(1,M)
    reset()
    expected=seg.tokens.clone()
    torch.cuda.synchronize()
    rng=Random(84712)
    pieces=[(a,b) for b in range(2,M+1) for a in range(1,b)]
    rows=[]
    for trial in range(6):
        rng.shuffle(pieces)
        for a,b in pieces:
            s,t,u=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            seg.start(seed)
            s.record()
            seg.stage(1,a)
            t.record()
            seg.stage(a,b)
            u.record()
            u.synchronize()
            assert torch.equal(seg.tokens[:,:b],expected[:,:b])
            if trial:rows.append(dict(start=a,end=b,repeat=trial,first_ms=s.elapsed_time(t),
                segment_ms=t.elapsed_time(u),both_ms=s.elapsed_time(u)))
    reset()
    seg.observe(0,M-1)
    checks=[]
    ops=[(kind,m) for g,kind,m in rules.ready if group==g]
    for trial in range(14):
        rng.shuffle(ops)
        for method,m in ops:
            b=m if trial%2==0 else min(1+trial%4,m)
            # Warmed, isolated host cost includes the one scalar sync.
            torch.cuda.synchronize()
            start=perf_counter_ns()
            seg.observe(m-b,m)
            result=rules.output(group,method,m)
            wait=perf_counter_ns()
            act=int(result.item())
            stop=perf_counter_ns()
            s,t,u=[torch.cuda.Event(enable_timing=True) for _ in range(3)]
            s.record()
            seg.observe(m-b,m)
            t.record()
            r=rules.output(group,method,m)
            u.record()
            u.synchronize()
            assert int(r.item())==act
            if trial>=2:checks.append(dict(method=method,m=m,b=b,trial=trial,host_s=(stop-start)*1e-9,
                         readback_s=(stop-wait)*1e-9,feature_ms=s.elapsed_time(t),predict_ms=t.elapsed_time(u)))
    write(path,dict(group=group,depth=M,checks=checks,pieces=rows,prompt='development',same_chain=True))

def prices(doc):
    M=doc['depth'];p=doc['pieces']
    diff=[[0.]*(M+1) for i in range(M+1)]
    unit={(a,b):median(v['segment_ms'] for v in p if (v['start'],v['end'])==(a,b))*.001
        for b in range(2,M+1) for a in range(1,b)}
    for a in range(2,M):
        for b in range(a+1,M+1):
            diff[a][b]=unit[1,a]+unit[a,b]-unit[1,b]
    # A difference may be negative, no truncation to make extra checks look costly.
    typical=median(diff[a][b] for a in range(2,M) for b in range(a+1,M+1))
    fees=[0.]
    for b in range(1,M):
        ss=[v['host_s'] for v in doc['checks'] if v['b']==b and v['method']=='utility']
        fees.append(median(ss))
    return dict(fees=fees+[fees[-1]],delta=diff,segment_mean=typical)
