"""Capture contiguous native MTP segments using the native KV metadata and LM head."""

from copy import copy

import torch
import triton
import triton.language as tl


@triton.jit
def feature_parts(Logits,Tokens,Parts,VOC:tl.constexpr,STRIDE:tl.constexpr,
                  FIRST:tl.constexpr,BLOCK:tl.constexpr,PARTS:tl.constexpr):
    row=tl.program_id(0)+FIRST
    part=tl.program_id(1)
    i=part*BLOCK+tl.arange(0,BLOCK)
    token=tl.load(Tokens+row).to(tl.int32)
    peak=tl.load(Logits+row*STRIDE+token).to(tl.float32)
    x=tl.load(Logits+row*STRIDE+i,i<VOC,other=peak).to(tl.float32)-peak
    exp=tl.where(i<VOC,tl.exp(x),0.0)
    # Padded entries and the selected argmax cannot contribute the runner-up.
    second=tl.max(tl.where((i<VOC)&(i!=token),x,float("-inf")))
    off=(row*PARTS+part)*3
    tl.store(Parts+off,tl.sum(exp))
    tl.store(Parts+off+1,tl.sum(tl.where((i<VOC)&(exp>0.0),x*exp,0.0)))
    tl.store(Parts+off+2,second)


@triton.jit
def feature_finish(Parts,Features,FIRST:tl.constexpr,PARTS:tl.constexpr,PAD:tl.constexpr):
    row=tl.program_id(0)+FIRST
    j=tl.arange(0,PAD)
    off=(row*PARTS+j)*3
    z=tl.sum(tl.load(Parts+off,j<PARTS,other=0.0))
    weighted=tl.sum(tl.load(Parts+off+1,j<PARTS,other=0.0))
    gap=-tl.max(tl.load(Parts+off+2,j<PARTS,other=float("-inf")))
    logz=tl.log(z)
    p1=1.0/z
    p2=p1*tl.exp(-gap)
    out=Features+row*8
    tl.store(out,p1)
    tl.store(out+1,p2)
    tl.store(out+2,p1-p2)
    tl.store(out+3,gap)
    tl.store(out+4,logz-weighted/z)
    tl.store(out+6,-logz)


class Captures:
    def __init__(self,draft,graph_runner,template,eagle,head_ref,keep_hidden=True,
                 depth=7,blockwise=False):
        from sglang.srt.model_executor.forward_context import ForwardContext,forward_context

        self.eagle=eagle
        self.draft=draft
        self.runner=graph_runner
        self.static=template
        self.forward_context=forward_context
        self.ForwardContext=ForwardContext
        self.head_ref=head_ref
        assert draft.topk==1 and draft.hot_token_id is None
        assert graph_runner.speculative_num_steps==depth and template.batch_size==1
        assert draft.draft_runner.canary_manager is None
        self.depth=depth
        self.blockwise=blockwise
        self.backend=graph_runner.draft_attn_backend
        self.tokens=graph_runner.buffers.topk_index.new_empty((1,depth))
        self.carry=torch.empty_like(template.spec_info.hidden_states)
        self.keep_hidden=keep_hidden
        vocab=draft.draft_runner.model_config.vocab_size
        self.logits=torch.empty((depth,vocab),dtype=torch.float32,device=self.tokens.device)
        self.hidden=self.carry.new_empty((depth,self.carry.shape[-1])) if keep_hidden else None
        self.values=self.logits.new_zeros((1,depth,8))
        self.block=1024
        self.parts=triton.cdiv(vocab,self.block)
        self.reduction=self.logits.new_empty((depth,self.parts,3))
        self.pool=torch.cuda.graph_pool_handle()
        self.graphs={}
        self.parts_graphs={}
        self.graphs_created=0

    def _forward_piece(self,start,end,keep):
        fb=copy(self.static)
        fb.spec_info=copy(self.static.spec_info)
        if start==0:
            self.backend.init_forward_metadata_in_graph(fb)
        fb.positions=self.static.positions+start
        locations=self.eagle.per_step_draft_out_cache_loc(self.static.out_cache_loc,1,1,self.depth)
        carry=self.static.spec_info.hidden_states if start==0 else self.carry
        for i in range(start,end):
            fb.input_ids=self.tokens[:,i].flatten()
            fb.out_cache_loc=locations[i]
            fb.spec_info.hidden_states=carry
            with self.forward_context(self.ForwardContext(attn_backend=self.backend.attn_backends[i])):
                out=self.draft.draft_runner.forward(fb).logits_output
            if keep:
                self.logits[i+1].copy_(out.next_token_logits[0])
                if self.hidden is not None:
                    own=self.head_ref()
                    assert own is not None and own.shape[-1]==self.hidden.shape[-1]
                    self.hidden[i+1].copy_(own[0])
            self.eagle.draft_topk1_postprocess(out.next_token_logits,fb.positions,self.tokens,i+1)
            carry=out.hidden_states
        self.carry.copy_(carry)

    def _stats(self,left,right):
        assert 0<=left<right<=self.depth
        feature_parts[(right-left,self.parts)](self.logits,self.tokens,self.reduction,
               self.logits.shape[-1],self.logits.stride(0),left,self.block,self.parts,num_warps=4)
        feature_finish[(right-left,)](self.reduction,self.values,left,self.parts,
                             triton.next_power_of_2(self.parts),num_warps=4)

    def _graph(self,fn):
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,pool=self.pool):
            fn()
        self.graphs_created+=1
        return graph

    def capture(self):
        draft=self.draft
        with (
            draft.draft_tp_context(draft.draft_runner.tp_group),
            self.eagle.speculative_moe_backend_context(),
            self.eagle.speculative_moe_a2a_backend_context(),
            self.forward_context(self.ForwardContext(attn_backend=self.backend)),
        ):
            self.tokens[:,:1].copy_(self.runner.buffers.topk_index)
            self.tokens[:,1:].zero_()
            self.logits.zero_()
            self.carry.copy_(self.static.spec_info.hidden_states)
            M=self.depth
            assert M in (7,15)
            pieces=[(a,b) for a in range(M-1) for b in range(a+1,M)]
            plain=[]
            observations=[(a,b) for b in range(1,M) for a in range(b) if a==0 or b-a<=6]
            for k,l in pieces:
                self.graphs[k,l,True]=self._graph(lambda:self._forward_piece(k,l,True))
            for k,l in plain:
                self.graphs[k,l,False]=self._graph(lambda:self._forward_piece(k,l,False))
            from p1_kernel import current
            self.p_only={r:self._graph(lambda:current(self,r)) for r in range(M-1)}
            from entropy import entropy
            self.entropy={r:self._graph(lambda:entropy(self,r)) for r in range(M-1)}
            for k,l in observations:
                self.parts_graphs[k,l]=self._graph(lambda:self._stats(k,l))
        return self

    def start(self,logits=None,hidden=None):
        self.tokens[:,:1].copy_(self.runner.buffers.topk_index)
        if logits is not None:
            self.logits[0].copy_(logits.reshape(-1))
        if hidden is not None and self.hidden is not None:
            self.hidden[0].copy_(hidden.reshape(-1))

    def stage(self,from_m,to_m,keep=True):
        if to_m==from_m:
            return
        assert 1<=from_m<to_m<=self.depth
        self.graphs[from_m-1,to_m-1,keep].replay()

    def observe(self,from_m,to_m):
        self.parts_graphs[from_m,to_m].replay()
        return self.values[:,:to_m]
