"""Isolated Graph inference cost on real out-of-fold feature vectors. No output is used for generation."""
import torch, numpy as np
from prepare import *
from plan import write
from jointR import bind,predict,feature
from time import perf_counter_ns
def measure(root,feedback):
    if not root.name.startswith('checkdevS') or (root/'heads.json').exists():return
    import gc
    device=feedback.device;cfg=Path('fit/selection')
    d=dict(np.load('analysis/selection.npz'))
    d['H']=np.load('fit/selection-history0.npz')['H']
    test=np.load(cfg/'eval.npz')['fold']==0
    tab=[]
    for key in read(cfg/'trained.json')['models']:
        model=read(cfg/(key+'.json'));pars=bind(model,device)
        v=model['features']
        if v in ('permuted','swap','matched'):v=read(cfg/'matched-parent.json')
        x=feature(d,v)[test,2][:24]
        # All inputs have been observed by m=3. Standalone head-only latency.
        x=torch.as_tensor(x,dtype=torch.float,device=device).contiguous()
        assert x.shape[1]==len(model['mu'])
        a=x[0:1].clone()
        dest=a.new_empty((1,16))
        def fn():dest.copy_(predict(a,pars,model['arch']))
        graph=feedback.seg._graph(fn)
        for j in range(len(x)):
            a.copy_(x[j:j+1])
            torch.cuda.synchronize();ev0,ev1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            ev0.record();t=perf_counter_ns()
            for _ in range(40):graph.replay()
            ev1.record();ev1.synchronize();dt=perf_counter_ns()-t
            assert dest.isfinite().all() and (dest>=0).all() and abs(dest.sum().item()-1)<2e-5
            if j>=4:tab.append(dict(name=key,arch=model['arch'],width=a.shape[1],parameters=sum(w.numel()+b.numel() for w,b in pars[2]),trial=j-4,gpu_us=ev0.elapsed_time(ev1)*25,host_us=dt/40000))
        del graph,pars
    write(root/'heads.json',tab)
