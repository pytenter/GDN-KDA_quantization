"""Isolated brackets for real, unmodified seed logits. Not used in formal requests."""
from plan import write
from time import perf_counter_ns
def collect(seg,rules,g,seed,path):
    import torch
    from features import vocab_entropy
    from decide3 import score
    from predict3 import apply,features,survival
    path.parent.mkdir(exist_ok=True)
    if path.exists():return
    seg.start(seed)
    rows=[]
    stream=torch.cuda.Stream()
    seg.observe(0,1)
    x=seg.logits[:1]
    rule=rules.ready[g,'pick0',1][2]
    signal=features(seg.values[:,:1],rule.ctx,rule.fx,rule.book)
    p=survival(apply(rule.pred,signal),rule.method)
    table={
      'standalone_top2':lambda:x.topk(2,dim=-1),
      'standalone_entropy':lambda:vocab_entropy(x),
      'fused_observation':lambda:seg.observe(0,1),
      'gpu_to_host_8_scalars':lambda:seg.values[0,0].cpu(),
      'controller':lambda:rules.output(g,'pick0',1),
      'controller_with_sync':lambda:int(rules.output(g,'pick0',1).item()),
    }
    from decide3 import policy
    for label,fn in [('action_only',lambda:policy(p,1,rule.s,rule.rule)),('head_only',lambda:survival(apply(rule.pred,signal),rule.method))]:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):fn()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):result=fn()
        table[label]=graph.replay
    for step in range(90):
        for name,fn in table.items():
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();start=perf_counter_ns();out=fn();ns=perf_counter_ns()-start;b.record();b.synchronize()
            if step>=10:rows.append(dict(group=g,rep=step-10,component=name,wall_launch_us=ns*.001,gpu_us=a.elapsed_time(b)*1000))
    write(path,dict(sample='first real prefill seed',group=g,trials=rows))
