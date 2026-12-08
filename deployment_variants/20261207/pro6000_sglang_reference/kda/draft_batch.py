"""Select and read per-request MTP KV without changing target history."""
from collections import defaultdict
from copy import copy
import os

import torch
import triton
import triton.language as tl

from budget import BUDGET, POLICY, DYNAMIC, RECENT, REMOTE, STRIDE
from state_adapter import PROMPTS
from ranking import select_blocks

KDA = os.environ["PRO_MODEL"] == "kda"
HEADS, KV_HEADS, DIM, TARGET_LAYER = (16,1,576,23) if KDA else (16,4,256,31)
BATCH=int(os.environ["PRO_BATCH"])
TRACE=os.environ["PRO_PHASE"]=="qual"
EVENTS=defaultdict(list)
REFRESH_TIMERS=defaultdict(list)


@triton.jit
def _indexes(Full,Ptr,Req,Old,Short,Dest,WIDTH:tl.constexpr,OLD:tl.constexpr,
             DYN:tl.constexpr,SUFFIX:tl.constexpr,STRIPE:tl.constexpr,T:tl.constexpr,HEADS_KV:tl.constexpr):
    row=tl.program_id(2)
    head=tl.program_id(1)
    t=tl.program_id(0)*T+tl.arange(0,T)
    start=tl.load(Ptr+row)
    history=tl.maximum(tl.load(Ptr+row+1)-start-SUFFIX,0)
    keep=tl.minimum(history,WIDTH)
    chosen=history-WIDTH+t
    if DYN:
        req=tl.load(Req+row)
        old=tl.load(Old+(req*HEADS_KV+head)*OLD+t,t<OLD,0)
        chosen=tl.where(t<OLD,old,chosen)
    logical=tl.where(history<=WIDTH,t,chosen)
    logical=tl.where(t>=keep,history+t-keep,logical)
    pos=tl.load(Short+row)
    count=tl.load(Short+row+1)-pos
    slot=tl.load(Full+start+logical,t<count,0)
    tl.store(Dest+head*STRIPE+pos+t,slot,t<count)


@triton.jit
def _observe(Q,Ptr,Req,Accept,Ring,Tag,W:tl.constexpr,T:tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)
    i=tl.program_id(2)*T+tl.arange(0,T)
    req=tl.load(Req+row)
    ok=(j<tl.load(Accept+row))&(req>0)
    pos=tl.load(Ptr+row+1)-tl.load(Ptr+row)+j
    slot=req*64+pos%64
    value=tl.load(Q+(row*4+j)*W+i,i<W,0)
    tl.store(Ring+slot*W+i,value,ok&(i<W))
    if tl.program_id(2)==0:tl.store(Tag+slot,pos,ok)


@triton.jit
def _accepted(Q,Pos,Req,Len,Accept,Output,Position,Length,Row,W:tl.constexpr,BLOCK:tl.constexpr):
    r=tl.program_id(0)
    j=tl.load(Accept+r)
    req=tl.load(Req+r)
    k=tl.arange(0,BLOCK)
    ok=(j>=0)&(j<4)&(req>0)
    q=tl.load(Q+(r*4+j)*W+k,ok&(k<W),0)
    tl.store(Output+req*W+k,q,ok&(k<W))
    tl.store(Position+req,tl.load(Pos+r*4+j,ok,-1),ok)
    tl.store(Length+req,tl.load(Len+r)+j+1,ok)
    tl.store(Row+req,j,ok)


class Selection:
    def __init__(self):
        self.schedule={}
        self.audit_frames={}
        self.audit_checks=set()
        self.rounds=defaultdict(int)

    def setup(self,backend,q,layer):
        self.keys=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        self.mapping=backend.req_to_token
        self.scale=float(layer.scaling)
        assert self.keys.shape[1:]==(KV_HEADS,DIM) and q.dtype==self.keys.dtype==torch.bfloat16
        if hasattr(self,"old"):return
        dev=q.device
        slots=self.mapping.shape[0]
        self.initial=torch.arange(REMOTE,device=dev,dtype=torch.int32).expand(KV_HEADS,-1)
        self.old=self.initial.expand(slots,-1,-1).clone()
        if DYNAMIC:
            self.ring=torch.zeros((slots,64,HEADS,DIM),device=dev,dtype=q.dtype)
            self.tags=torch.full((slots,64),-1,device=dev,dtype=torch.long)
        if POLICY=="F":
            self.guide=torch.empty((slots,1,HEADS,DIM),device=dev,dtype=q.dtype)
            self.pos,self.length,self.row=[torch.full((slots,),-1,device=dev,dtype=torch.long) for _ in range(3)]

    def gather_target(self,backend,q,layer,batch):
        n=batch.batch_size
        self.target_keys=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        self.target_mapping=backend.req_to_token
        self.target_scale=float(layer.scaling)
        assert self.target_keys.dtype==q.dtype==torch.bfloat16 and self.target_keys.shape[1:]==(KV_HEADS,DIM)
        if not hasattr(self,"query_stage"):
            self.query_stage=q.new_empty((BATCH,4,HEADS,DIM))
            self.pos_stage=batch.positions.new_empty((BATCH,4))
            self.req_stage=batch.req_pool_indices.new_empty((BATCH,))
            self.len_stage=batch.positions.new_empty((BATCH,))
        self.query_stage[:n].copy_(q.reshape(n,4,HEADS,DIM))
        self.pos_stage[:n].copy_(batch.positions.reshape(n,4))
        self.req_stage[:n].copy_(batch.req_pool_indices)
        ptr=backend.forward_metadata.kv_indptr
        self.len_stage[:n].copy_(ptr[1:n+1]-ptr[:n])

    def accepted(self,index):
        _accepted[(index.numel(),)](self.query_stage,self.pos_stage,self.req_stage,self.len_stage,
                   index,self.guide,self.pos,self.length,self.row,HEADS*DIM,triton.next_power_of_2(HEADS*DIM),num_warps=8)

    @torch.inference_mode()
    def select(self,req,n,prefill):
        dev=self.keys.device
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        ids=torch.arange(n,device=dev)
        if POLICY=="F" and not prefill:
            pos=self.pos[req:req+1]
            torch._assert_async(((self.length[req:req+1]==n)&(pos==n-1)).all(),"Incorrect target refresh query")
            assert self.target_keys.data_ptr()!=self.keys.data_ptr()
            scores=select_blocks(self.guide[req],self.target_keys,self.target_mapping[req,ids],n,pos,self.target_scale)
            signal="target"
        else:
            pos=torch.arange(n-64,n,device=dev)
            idx=pos%64
            torch._assert_async((self.tags[req,idx]==pos).all(),"Committed query ring mismatch")
            scores=select_blocks(self.ring[req,idx],self.keys,self.mapping[req,ids],n,pos,self.scale)
            signal="draft"
        self.old[req].copy_(scores)
        end.record()
        trigger=self.schedule[req][0]
        assert prefill or trigger is not None
        self.schedule[req][0]=n+128 if prefill else trigger+128*(1+(n-trigger)//128)
        event=dict(prefill=prefill,history=n,signal=signal,next_draft_round=self.rounds[req] if not prefill else None)
        if TRACE:
            event.update(query_pos=pos.tolist(),selected=scores.tolist())
            if signal=="target":event["accepted_row"]=self.row[req].item()
        EVENTS[req].append(event)
        REFRESH_TIMERS[req].append((begin,end))

    def prefill(self,fn,backend,args,kw,fb):
        result=fn(backend,*args,**kw)
        if not DYNAMIC:return result
        q=args[0].reshape(-1,HEADS,DIM)
        start=0
        for req,prefix,n in zip(fb.req_pool_indices.tolist(),fb.extend_prefix_lens_cpu,fb.extend_seq_lens_cpu):
            goal=PROMPTS[req]
            if prefix==0:
                self.schedule[req]=[None,goal]
                self.rounds[req]=0
                self.old[req].copy_(self.initial)
                self.tags[req].fill_(-1)
                EVENTS[req].clear()
                REFRESH_TIMERS[req].clear()
            obs=min(64,n)
            pos=torch.arange(prefix+n-obs,prefix+n,device=q.device)
            self.ring[req].index_copy_(0,pos%64,q[start+n-obs:start+n])
            self.tags[req].index_copy_(0,pos%64,pos)
            if prefix+n==goal and goal>BUDGET:self.select(req,goal,True)
            start+=n
        assert start==len(q)
        return result

    def refresh(self,batch):
        if not DYNAMIC:return
        ready=[]
        for i,r in enumerate(batch.reqs):
            req=r.kv.req_pool_idx
            self.rounds[req]+=1
            trigger,upper=self.schedule[req]
            if trigger is None:continue
            upper+=4
            self.schedule[req][1]=upper
            if upper>=trigger:ready.append((i,req,trigger))
        if not ready:return
        if batch.seq_lens_cpu is None:
            idx=torch.tensor([i for i,_,_ in ready],device=batch.seq_lens.device)
            actual=batch.seq_lens.index_select(0,idx).tolist()
        else:actual=[int(batch.seq_lens_cpu[i]) for i,_,_ in ready]
        for length,(_,req,trigger) in zip(actual,ready):
            assert length<=self.schedule[req][1]
            self.schedule[req][1]=length
            if length>=trigger:self.select(req,length,False)

    def attend(self,fn,backend,args,kw,fb,suffix):
        if not KDA:
            from gdn_indexed_decode import decode_attention_fwd
            from gdn_indexed_extend import extend_attention_fwd
        meta=backend.forward_metadata
        assert backend.use_mla == KDA and meta.custom_mask is None
        assert backend.enable_deterministic == KDA
        q=args[0]
        ptr,full=meta.kv_indptr,meta.kv_indices
        rows=fb.batch_size
        ids=fb.req_pool_indices
        if not hasattr(backend,"_budget_slots"):
            backend._budget_slots=torch.empty((KV_HEADS,BATCH*STRIDE),device=q.device,dtype=torch.int32)
        slots=backend._budget_slots
        reduced=copy(meta)
        count=(ptr[1:]-ptr[:-1]).clamp(max=BUDGET+suffix)
        assert count.numel()==rows
        short=torch.cat((ptr[:1],count.cumsum(0,dtype=ptr.dtype)))
        _indexes[(triton.cdiv(STRIDE,128),KV_HEADS,rows)](full,ptr,ids,self.old,short,slots,
                   BUDGET,REMOTE,DYNAMIC,suffix,STRIDE*BATCH,128,KV_HEADS)
        if suffix:
            reduced.num_kv_splits=torch.empty_like(meta.num_kv_splits)
            backend.get_num_kv_splits(reduced.num_kv_splits,count)
        elif DYNAMIC:
            flat=q.reshape(rows*4,-1).contiguous()
            _observe[(rows,4,triton.cdiv(flat.shape[1],256))](flat,ptr,ids,fb.spec_info.num_accept_tokens,
                   self.ring,self.tags,flat.shape[1],256)
        if TRACE:
            # The next draft substep can reuse SGLang's indptr and page table.
            # Freeze the addresses seen by this actual consumer at replay.
            limit=full.untyped_storage().nbytes()//full.element_size()-full.storage_offset()
            table=full.as_strided((limit,),(1,),full.storage_offset())
            self.audit_frames[suffix]=(ptr.clone(),table.clone(),ids.clone(),short.clone(),slots.clone())
        reduced.kv_indptr,reduced.kv_indices=short,slots[0] if KDA else slots
        if KDA:
            backend.forward_metadata=reduced
            try:
                return fn(backend,*args,**kw)
            finally:
                backend.forward_metadata=meta
        name="decode_attention_fwd" if suffix else "extend_attention_fwd"
        old=getattr(backend,name)
        setattr(backend,name,decode_attention_fwd if suffix else extend_attention_fwd)
        backend.forward_metadata=reduced
        try:return fn(backend,*args,**kw)
        finally:
            setattr(backend,name,old)
            backend.forward_metadata=meta

    def audit(self,batch,suffixes):
        if not TRACE:return
        import json
        from pathlib import Path

        result=[]
        for suffix in suffixes:
            if suffix not in self.audit_frames:
                continue
            ptr,full,ids,short,slots=self.audit_frames[suffix]
            native=ptr.tolist()
            limited=short.tolist()
            reqs=ids.tolist()
            if not 0<native[-1]<=full.numel():
                raise AssertionError(("invalid live page table span",suffix,native,full.numel()))
            if native[-1]<=BUDGET:continue
            full=full.as_strided((native[-1],),(1,),full.storage_offset())
            for i,r in enumerate(batch.reqs):
                assert r.kv.req_pool_idx==reqs[i]
                n=native[i+1]-native[i]-suffix
                if n<=BUDGET:continue
                generation_refreshes=sum(not event["prefill"] for event in EVENTS[reqs[i]])
                key=(r.rid,suffix,min(generation_refreshes,2))
                if key in self.audit_checks:continue
                p=torch.arange(n-(RECENT if DYNAMIC else BUDGET),n+suffix,device=ptr.device).expand(KV_HEADS,-1)
                if DYNAMIC:p=torch.cat((self.old[reqs[i]].long(),p),dim=1)
                assert (limited[i+1]-limited[i])==BUDGET+suffix,(suffix, i, native, limited, BUDGET)
                assert all(z.unique().numel()==BUDGET+suffix for z in p)
                assert torch.equal(full[native[i]+p],slots[:,limited[i]:limited[i+1]])
                result.append(dict(request=r.rid,slot=reqs[i],heads=KV_HEADS,history=BUDGET,
                                   native_history=n,private=suffix,decode_refreshes=generation_refreshes))
                self.audit_checks.add(key)
        if result:
            output=Path(os.environ["GDN_EVIDENCE"])/"draft-reads.jsonl"
            with output.open("a") as stream:
                for receipt in result:stream.write(json.dumps(receipt)+"\n")


def install():
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend, TritonMultiStepDraftBackend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    selection=Selection()
    init=TritonMultiStepDraftBackend.__init__
    def constructor(self,*args,**kwargs):
        init(self,*args,**kwargs)
        for i,backend in enumerate(self.attn_backends,1):
            backend._draft_suffix=i
    TritonMultiStepDraftBackend.__init__=constructor
    extend="_forward_extend_unified" if KDA else "forward_extend"
    for method in ("forward_decode",extend):
        base=getattr(TritonAttnBackend,method)
        def route(self,*args,_base=base,_method=method,**kw):
            if _method == "_forward_extend_unified":
                q, _, layer, fb = args[:4]
            else:
                q, _, _, layer, fb = args[:5]
            if not self.is_draft_runner:
                if (POLICY=="F" and _method==extend and fb.forward_mode.is_target_verify()
                        and int(layer.layer_id)==TARGET_LAYER):
                    selection.gather_target(self,q,layer,fb)
                return _base(self,*args,**kw)
            selection.setup(self,q,layer)
            if _method=="forward_decode":
                return selection.attend(_base,self,args,kw,fb,self._draft_suffix)
            if fb.forward_mode.is_draft_extend_v2():
                return selection.attend(_base,self,args,kw,fb,0)
            return selection.prefill(_base,self,args,kw,fb)
        setattr(TritonAttnBackend,method,route)
    propose=EagleDraftWorker.draft
    def draft(worker,batch):
        selection.refresh(batch)
        result=propose(worker,batch)
        if TRACE:selection.audit(batch,(1,2))
        return result
    EagleDraftWorker.draft=draft
    if TRACE:
        original_extend=EagleDraftWorker._draft_extend_for_decode
        def extend_and_check(worker,batch,*args,**kwargs):
            output=original_extend(worker,batch,*args,**kwargs)
            selection.audit(batch,(0,))
            return output
        EagleDraftWorker._draft_extend_for_decode=extend_and_check
    if POLICY=="F":
        original=HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
        def commit(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,
                   model,req_pool_indices=None):
            result=original(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,
                            model,req_pool_indices)
            selection.accepted(last_correct_step_indices)
            return result
        HybridLinearAttnBackend.update_mamba_state_after_mtp_verify=commit
