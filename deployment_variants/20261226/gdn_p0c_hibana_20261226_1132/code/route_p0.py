"""Require a real dispatch on every captured width. Instrumented replays
are separate from wall timing. An event pair is reread before graph reuse."""
import os, importlib, collections
from functools import wraps
SNAP=os.environ['P0_BACKEND']=='S'
DIAG=os.environ['P0_MODE']=='diag'
hits=collections.Counter()
markers=collections.defaultdict(list)

def install():
    import torch
    from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
    import attention
    mod=importlib.import_module('sglang.kernels.ops.attention.fla.gdn_replayssm_spec_decode')
    from coherent import spec
    assert mod.gdn_replayssm_spec_decode is spec
    if SNAP:
        from snap_aligned import snapshot
    def observed(label,width,fn):
        if not torch.cuda.is_current_stream_capturing():return fn()
        hits[label,width]+=1
        if not DIAG:return fn()
        a=torch.cuda.Event(enable_timing=True,external=True)
        b=torch.cuda.Event(enable_timing=True,external=True)
        a.record()
        y=fn()
        b.record()
        markers[label,width].append((a,b))
        return y
    def sr(self,**kw):
        assert SNAP,'unexpected Snapshot dispatch'
        return observed('gdn',kw['v'].numel()//4096,lambda:snapshot(**kw))
    def rr(**kw):
        assert not SNAP,'unexpected ReplaySSM dispatch'
        return observed('gdn',kw['v'].numel()//4096,lambda:spec(**kw))
    GDNKernelDispatcher.target_verify=sr
    mod.gdn_replayssm_spec_decode=rr
    if DIAG:
        from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
        base=TritonAttnBackend.__init__
        @wraps(base)
        def init(self,*a,**kw):
            base(self,*a,**kw)
            if not hasattr(self,'replay_verify_seen'):return
            f=self.verify_shared_kv_fwd
            @wraps(f)
            def call(*a,**kw):
                return observed('attn',int(attention.WIDTH),lambda:f(*a,**kw))
            self.verify_shared_kv_fwd=call
        TritonAttnBackend.__init__=init

def proof():
    rows={w:hits['gdn',w] for w in range(2,17)}
    assert all(n>=24 and n%24==0 for n in rows.values()),rows
    return dict(backend='S' if SNAP else 'R',diagnostic=DIAG,gdn_captures=rows,
                recurrent='FP32',snapshot='aligned2 all-position FP32, native scatter' if SNAP else None)

def times(w):
    import torch
    torch.cuda.synchronize()
    res={}
    for name,n in [('gdn',24),('attn',8)]:
        items=markers[name,w]
        assert len(items)>=n and len(items)%n==0,(name,w,len(items))
        dt=[a.elapsed_time(b) for a,b in items[-n:]]
        assert min(dt)>=0 and sum(dt)>0
        res[name+'_ms']=sum(dt)
    return res
