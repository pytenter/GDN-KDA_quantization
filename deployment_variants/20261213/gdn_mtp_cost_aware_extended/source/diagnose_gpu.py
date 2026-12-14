"""Diagnostic-only CUDA events. Captured GDN nodes are NOT used for clean timing."""
from functools import wraps
from collections import defaultdict
import attention

class Detail:
    def __init__(self):
        import torch
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.speculative import eagle_worker_common as common
        from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker,EAGLEWorkerV2
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
        self.torch=torch
        self.nodes=defaultdict(list)
        self.spans=None
        original=GDNAttnBackend._replayssm_target_verify
        @wraps(original)
        def checkpoint(backend,**kwargs):
            if not torch.cuda.is_current_stream_capturing():
                return original(backend,**kwargs)
            width=int(kwargs['draft_token_num'])
            start,end=[torch.cuda.Event(enable_timing=True,external=True) for _ in (1,2)]
            start.record()
            y=original(backend,**kwargs)
            end.record()
            self.nodes[width].append((start,end))
            return y
        GDNAttnBackend._replayssm_target_verify=checkpoint
        def instrument(owner,meth,label):
            orig=getattr(owner,meth)
            @wraps(orig)
            def wrapper(*a,**kw):
                if self.spans is None:return orig(*a,**kw)
                t,u=self.spans[label]
                t.record()
                y=orig(*a,**kw)
                u.record()
                self.seen.add(label)
                return y
            setattr(owner,meth,wrapper)
        instrument(EagleDraftWorker,"draft","proposal")
        instrument(EagleDraftWorker,"_draft_extend_for_decode","extend")
        instrument(EAGLEWorkerV2,"verify","verify_inclusive")
        instrument(DecodeCudaGraphRunner,"execute","target_graph")
        instrument(common,"commit_mamba_states_after_verify","commit")
    def start(self):
        self.spans={n:(self.torch.cuda.Event(enable_timing=True),self.torch.cuda.Event(enable_timing=True))
                    for n in ('proposal','extend','verify_inclusive','commit','target_graph')}
        self.seen=set()
    def end(self,width):
        assert set(self.spans)==self.seen,self.seen
        spans={k:a.elapsed_time(b) for k,(a,b) in self.spans.items()}
        self.spans=None
        nodes=self.nodes[width]
        assert len(nodes)>=24 and len(nodes)%24==0,(width,len(nodes))
        spans['gdn_layers']=[a.elapsed_time(b) for a,b in nodes[-24:]]
        spans['gdn_flush']=sum(spans['gdn_layers'])
        assert min(spans['gdn_layers'])>=0 and 0<spans['gdn_flush']<=spans['target_graph']+.02,spans
        return spans
