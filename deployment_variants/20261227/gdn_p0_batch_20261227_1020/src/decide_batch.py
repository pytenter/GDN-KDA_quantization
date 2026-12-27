"""Batched, causal F1b + TAU40. One device-to-host vector per sequential judgement.
Physical verify/extend graphs cover k=3,7,11,15. Effective per-request k is never rounded.
"""
import torch,triton,triton.language as tl
from copy import copy
from time import perf_counter_ns
from v3_segments import Captures
from predict3 import bind,apply,survival
from live import marginal

@triton.jit
def parts(L,T,A,R:tl.constexpr,V:tl.constexpr,S:tl.constexpr,P:tl.constexpr):
 j=tl.program_id(0)
 z=tl.program_id(1)
 i=j*1024+tl.arange(0,1024)
 p=tl.load(L+z*S+tl.load(T+z*15+R).to(tl.int32)).to(tl.float32)
 x=tl.load(L+z*S+i,i<V,other=p).to(tl.float32)-p
 tl.store(A+z*P+j,tl.sum(tl.where(i<V,tl.exp(x),0.0)))

@triton.jit
def finish(A,F,R:tl.constexpr,P:tl.constexpr,N:tl.constexpr):
 z=tl.program_id(0)
 i=tl.arange(0,N)
 tl.store(F+z*15+R,1./tl.sum(tl.load(A+z*P+i,i<P,other=0.)))

class Segments:
    _graph=Captures._graph
    def __init__(self,d,template,eagle,model):
        from sglang.srt.model_executor.forward_context import ForwardContext,forward_context
        self.forward_context=forward_context;self.ForwardContext=ForwardContext
        self.runner=d.cuda_graph_runner;self.backend=self.runner.draft_attn_backend
        self.draft=d;self.static=template;self.eagle=eagle
        b=self.b=template.batch_size
        assert self.runner.speculative_num_steps==15 and d.topk==1 and d.hot_token_id is None
        assert d.draft_runner.canary_manager is None and self.static.spec_info.hidden_states.size(0)==b
        self.tokens=self.runner.buffers.topk_index.new_zeros((b,15))
        self.carry=torch.zeros_like(self.static.spec_info.hidden_states)
        self.vocab=d.draft_runner.model_config.vocab_size
        self.logits=torch.zeros((b,self.vocab),device='cuda',dtype=torch.float32)
        self.conf=self.logits.new_zeros((b,15))
        self.p=triton.cdiv(self.vocab,1024)
        self.tmp=self.logits.new_empty((b,self.p))
        self.output=torch.empty(b,device='cuda',dtype=torch.int32)
        self.read=torch.empty(b,dtype=torch.int32,pin_memory=True)
        self.pool=torch.cuda.graph_pool_handle();self.graphs_created=0
        h=model['live']['speed8']['linearTau11']
        assert h['feature']=='F1b' and h['p12_tau']==.4 and len(h['heads'])==14
        self.heads={int(i):bind(v,self.logits.device) for i,v in h['heads'].items()}
        self.price=self.logits.new_tensor(h['p12_tau'])
        self.predict={};self.step={}
    def advance(self,j):
        fb=copy(self.static); fb.spec_info=copy(self.static.spec_info)
        if not j:self.backend.init_forward_metadata_in_graph(fb)
        fb.positions=self.static.positions+j
        locations=self.eagle.per_step_draft_out_cache_loc(self.static.out_cache_loc,self.b,1,15)
        fb.input_ids=self.tokens[:,j].contiguous()
        fb.out_cache_loc=locations[j]
        fb.spec_info.hidden_states=self.carry if j else self.static.spec_info.hidden_states
        with self.forward_context(self.ForwardContext(attn_backend=self.backend.attn_backends[j])):
            out=self.draft.draft_runner.forward(fb).logits_output
        self.logits.copy_(out.next_token_logits)
        self.eagle.draft_topk1_postprocess(out.next_token_logits,fb.positions,self.tokens,j+1)
        self.carry.copy_(out.hidden_states)
    def choose(self,m):
        parts[(self.p,self.b)](self.logits,self.tokens,self.tmp,m-1,self.vocab,self.logits.stride(0),self.p,num_warps=4)
        finish[(self.b,)](self.tmp,self.conf,m-1,self.p,triton.next_power_of_2(self.p),num_warps=4)
        p=survival(apply(self.heads[m],self.conf[:,:m]),'logit')
        self.output.copy_(marginal(p,m,self.price).max(1).indices+m)
    def capture(self):
        d=self.draft
        with (d.draft_tp_context(d.draft_runner.tp_group),
              self.eagle.speculative_moe_backend_context(),self.eagle.speculative_moe_a2a_backend_context(),
              self.forward_context(self.ForwardContext(attn_backend=self.backend))):
            # Rebind each segment to the native per-size metadata, not the
            # views left over from the last native capture (normally B=1).
            assert self.static.batch_size==self.b and len(self.backend.attn_backends)==14
            before=[a.forward_metadata.kv_indptr.numel() for a in self.backend.attn_backends]
            self.backend.init_forward_metadata_out_graph(self.static,in_capture=True)
            self.static.mark_forward_metadata_ready()
            for step,a in enumerate(self.backend.attn_backends):
                ptr=a.forward_metadata.kv_indptr
                assert ptr.numel()==self.b+1 and ptr.data_ptr()==self.backend.kv_indptr[step].data_ptr()
                assert a.forward_metadata.kv_indices.data_ptr()==self.backend.cuda_graph_kv_indices[step].data_ptr()
            print("D_CAPTURE_KV",self.b,"before",sorted(set(before)),"after",self.b+1,"steps",14,flush=True)
            for j in range(14):
                self.step[j]=self._graph(lambda:self.advance(j))
                self.predict[j+1]=self._graph(lambda:self.choose(j+1))
        assert self.graphs_created==28
        return self
    def propose(self,seeds,log,diag):
        b=self.b
        self.tokens[:,:1].copy_(self.runner.buffers.topk_index[:b])
        self.logits.copy_(seeds)
        depths=[0]*b;why=[[] for _ in depths];elapsed=0
        for m in range(1,15):
            self.predict[m].replay()
            start=perf_counter_ns()
            self.read.copy_(self.output,non_blocking=False)
            decisions=self.read.tolist()
            elapsed+=perf_counter_ns()-start
            if diag:
                a=self.logits.softmax(-1).amax(-1)
                torch.testing.assert_close(self.conf[:,m-1],a,rtol=4e-5,atol=3e-5)
                assert torch.equal(self.logits.argmax(-1),self.tokens[:,m-1])
                p=survival(apply(self.heads[m],self.conf[:,:m]),'logit')
                expected=m+torch.cat([p.new_zeros((b,1)),(p[:,m:]-.4).cumsum(1)],1).argmax(1)
                assert expected.tolist()==decisions
            for i,answer in enumerate(decisions):
                if depths[i]:continue
                assert m<=answer<=15
                why[i].append(answer)
                if answer<=m+1:depths[i]=m+1
            # TAU40 always requests one more, including the final extension.
            self.step[m-1].replay()
            if all(depths):break
        assert max(depths)==m+1<=15 and min(depths)>=2
        width=next(n for n in (3,7,11,15) if n>=max(depths))
        # Padding after a lock uses only scratch KV. Verification stops at the first masked candidate.
        packed=self.tokens[:,:width].contiguous()
        if width>m+1:packed[:,m+1:].zero_()
        log.update(k=depths,physical=width,judged=why,sync_ns=elapsed,proposal_width=m+1)
        return packed

