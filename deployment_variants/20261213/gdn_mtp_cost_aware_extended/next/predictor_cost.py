"""Measure all candidate continuation heads, independent of clean decoding."""
from pathlib import Path
import json,os,sys
from time import perf_counter_ns
from statistics import median
from prepare import read,file_hash
from plan import write
import torch,numpy as np
from fit_extended import grid,hardware,dataset,take
from utility_models import train_policy
from extended_cuda import OnlineRule
from scan_analysis import csvout

def build(d,cap):
    torch.set_num_threads(1)
    target=d/'fit'/f'k{cap}'
    cfg=read(target/'controller.json')
    ds=dataset(d,cap)
    with np.load(target/'oof-446.npz') as p:
        probs={int(m):p[m] for m in p.files if m!='prefix'}
        assert np.array_equal(p['prefix'],ds['prefix'])
    for g in ('speed8','speed32'):
        tr=take(ds,ds['group']==g,probs)
        costs=hardware(d,g,cap)
        values={k:train_policy(v,tr,costs['fees'],446,segments=costs) for k,v in grid().items()}
        write(target/f'benchmark-only-{g}.json',values)

def measure(d,cap):
    assert torch.cuda.device_count()==1 and 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==os.environ['MOTIVATION_GPU']
    target=d/'fit'/f'k{cap}'
    cfg=read(target/'controller.json')
    micro=[]
    torch.set_float32_matmul_precision('highest')
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for g in ('speed8','speed32'):
            states=[r for r in cfg['cpu_checks'] if r['group']==g]
            bank=[(torch.tensor([x['features']],device='cuda',dtype=torch.float32),torch.tensor(float(x['ctx']),device='cuda')) for x in states]
            f=bank[0][0].clone();ctx=bank[0][1].clone()
            for name,p in read(target/f'benchmark-only-{g}.json').items():
                cfg['groups'][g]['v2']=p
                for m in range(1,cap):
                    rule=OnlineRule(cfg,g,'v2',m,f,ctx)
                    graph=torch.cuda.CUDAGraph()
                    for i in range(4):rule.value()
                    with torch.cuda.graph(graph,stream=stream):
                        result=rule.value()
                    graph.replay()
                    for i,(x,c) in enumerate(bank):
                        f.copy_(x);ctx.copy_(c)
                        s,t=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        stream.synchronize()
                        start=perf_counter_ns()
                        graph.replay()
                        wait=perf_counter_ns()
                        action=int(result.item())
                        end=perf_counter_ns()
                        s.record()
                        for j in range(20):graph.replay()
                        t.record()
                        t.synchronize()
                        assert int(result.item())==action
                        head=p['heads'].get(str(m),{})
                        micro.append(dict(group=g,model=name,m=m,trial=i,observed=states[i]['prefix'],
                             gpu_us=s.elapsed_time(t)*50,host_us=(end-start)*.001,scalar_us=(end-wait)*.001,
                             n_param=head.get('n_param',0),train_s=head.get('fit_seconds',0.),action=action))
                    del result,graph,rule
    csvout(target/'latency-models.csv',micro)
    write(target/'latency-done.json',dict(rows=len(micro),hash=file_hash(target/'latency-models.csv')))

if __name__=='__main__':
    (build if sys.argv[1]=='build' else measure)(Path(sys.argv[2]),int(sys.argv[3]))
