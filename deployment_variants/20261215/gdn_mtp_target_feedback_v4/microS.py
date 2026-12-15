"""Separate, real logit component measurements. Keep the served feedback state intact."""
from time import perf_counter_ns
from plan import write
from pathlib import Path
from features import vocab_entropy
import torch
def measure(root,fb,r,k,result):
    tag=r['method'];group=r['group']
    f=root/f'breakdown-{group}-{tag}.json'
    if f.exists() or r['key'].startswith('warm-') or k<2:return
    saved=[v.clone() for v in (*fb.buffers,fb.hist)]
    L=result.logits_output.next_token_logits
    mode=fb.cfg['joint'][group][tag]['feedback']
    s=fb.seg;rules=fb.rules
    pos=min(k,14)
    fns={'draft_stats':lambda:s.observe(pos-1,pos),'controller':lambda:rules.output(group,tag,pos),
         'controller_readback':lambda:int(rules.output(group,tag,pos).item()),
         'decision_total':lambda:(s.observe(pos-1,pos),int(rules.output(group,tag,pos).item())),
         'target_feedback_total':lambda:fb.record(result,k,mode)}
    def capture(fn):
        return s._graph(fn).replay
    # Separate standalone kernels are not additive, especially with Graph replay.
    if mode=='full':
        from historyR import summarize,step
        y=L.float();logz=y.logsumexp(1);gap=y.amax(1);id=fb.ids[:k]
        sub=[('target_lse',lambda:y.logsumexp(1)),('target_top2',lambda:y.topk(2,1)),
            ('target_entropy',lambda:vocab_entropy(y)),('target_light',lambda:(y.topk(2,1),y[:k].gather(1,id[:,None]))),
            ('target_divergence',lambda:logz[:k]-y[:k].gather(1,id[:,None])[:,0]+s.values[0,:k,6]),
            ('history_update',lambda:(step(fb.buffers,*summarize(fb.cv,fb.tmpT,fb.tmpP,fb.actual,fb.depth,*fb.counts)),fb.state()))]
        for label,op in sub:fns[label]=capture(op)
    from jointR import predict
    spec=fb.cfg['joint'][group][tag]['model']
    params=fb.heads[group,tag]
    from historyR import current,columns
    h=torch.cat([current(s.values.index_select(2,fb.xids),pos),fb.hist],1)[:,columns(spec['features'])]
    fns['head_only']=capture(lambda:predict(h,params,spec['arch']))
    from jointR import survival
    prob=predict(h,params,spec['arch']);cost=fb.pending[group,tag][2]
    rho=fb.pending[group,tag][0]['book']['rho']
    fns['continuation_test']=capture(lambda:(survival(prob)[0,pos:].cumsum(0)-rho*(cost[pos:]-cost[pos-1])).amax()>0)
    probe=rules.output(group,tag,pos)
    fns['read_scalar']=lambda:int(probe.item())
    fns['graph_launch']=capture(lambda:probe.add_(0))
    rows=[]
    for trial in range(45):
        for name,fn in fns.items():
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize();a.record();t=perf_counter_ns();fn();b.record();b.synchronize()
            dt=(perf_counter_ns()-t)*.001
            if trial>=5:rows.append(dict(name=name,trial=trial-5,wall_us=dt,gpu_us=a.elapsed_time(b)*1000))
    # External CUDA events perturb a 50-us path. A separate clock ends on the action's own readback.
    for trial in range(65):
        torch.cuda.synchronize()
        t=perf_counter_ns();s.observe(pos-1,pos);q=rules.output(group,tag,pos);sent=perf_counter_ns()
        code=int(q.item());end=perf_counter_ns()
        if trial>=5:
            for label,ns in [('native_decision',(end-t)),('scalar_wait',(end-sent)),('dispatch',(sent-t))]:
                rows.append(dict(name=label,trial=trial-5,wall_us=ns*.001,gpu_us=None))
    # Amortized wall for the exact once-per-round replay incl D2D; exclude timers from the loop.
    for trial in range(10):
        torch.cuda.synchronize();t=perf_counter_ns()
        for _ in range(20):fb.record(result,k,mode)
        torch.cuda.synchronize();end=perf_counter_ns()
        rows.append(dict(name='native_feedback',trial=trial,wall_us=(end-t)*.00005,gpu_us=None))
    for buf,val in zip((*fb.buffers,fb.hist),saved):buf.copy_(val)
    write(f,dict(mode=mode,group=group,method=tag,key=r['key'],width=k+1,rows=rows))
