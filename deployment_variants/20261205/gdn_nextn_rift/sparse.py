"""Batch-one NEXTN draft attention selection. All absolute position and KV write tensors stay native."""
from copy import copy
import hashlib
import os
from pathlib import Path
import time
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer

BUDGET=4096
RECENT=2048
INTERVAL=128
OBSERVERS=64

@triton.jit
def _compact(Full,Ptr,Old,Out,Short,Logical,SUFFIX:tl.constexpr,DYNAMIC:tl.constexpr,AUDIT:tl.constexpr,B:tl.constexpr):
    ii=tl.program_id(0)*B+tl.arange(0,B)
    count=tl.load(Ptr+1)
    history=tl.maximum(0,count-SUFFIX)
    kept=tl.minimum(4096,history)
    if DYNAMIC:
        old=tl.load(Old+ii,ii<2048,0)
        pos=tl.where(ii<2048,old,history-4096+ii)
    else:
        pos=history-4096+ii
    pos=tl.where(history<=4096,ii,pos)
    pos=tl.where(ii>=kept,history+ii-kept,pos)
    mask=ii<tl.minimum(count,kept+SUFFIX)
    phys=tl.load(Full+pos,mask,0)
    tl.store(Out+ii,phys,mask)
    if AUDIT: tl.store(Logical+ii,pos,mask)
    if tl.program_id(0)==0:
        tl.store(Short,0)
        tl.store(Short+1,tl.minimum(count,kept+SUFFIX))

@triton.jit
def _observe_queries(Q,Ring,Tags,Prefix,Accepted,WIDTH:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    j=tl.program_id(1)*B+tl.arange(0,B)
    n=tl.load(Accepted)
    pos=tl.load(Prefix+1)+row
    q=tl.load(Q+row*WIDTH+j,j<WIDTH,0)
    tl.store(Ring+(pos%64)*WIDTH+j,q,(row<n)&(j<WIDTH))
    if tl.program_id(1)==0:
        tl.store(Tags+pos%64,pos,row<n)

@triton.jit
def _stamp(Times,Counts,Accum,SLOT:tl.constexpr,BEGIN:tl.constexpr):
    now=globaltimer().to(tl.int64)
    if BEGIN:
        tl.store(Times+SLOT,now)
    else:
        old=tl.load(Accum+SLOT)
        tl.store(Accum+SLOT,old+now-tl.load(Times+SLOT))
        tl.store(Counts+SLOT,tl.load(Counts+SLOT)+1)

class Selection:
    def __init__(self,arm,audit,profile,folder):
        self.arm=arm
        self.audit=audit
        self.profile=profile
        self.folder=folder
        self.old=None
        self.refreshed=-1
        self.refresh_count=0
        self.next_refresh=0
        self.last_sample={}
        self.passed={}
        self.label=None
        self.initial=0
        self.by_head=None
        self.audit_refresh=[]
        self.measured_refresh=[]

    def setup(self,q,layer):
        if self.old is not None: return
        d=q.device
        self.old=torch.arange(2048,dtype=torch.int32,device=d)
        self.ring=torch.zeros((OBSERVERS,layer.tp_q_head_num,layer.qk_head_dim),device=d,dtype=q.dtype)
        self.tags=torch.full((OBSERVERS,),-1,device=d,dtype=torch.int64)
        self.scale=float(layer.scaling)
        self.times=torch.zeros(8,device=d,dtype=torch.int64)
        self.counts=torch.zeros_like(self.times)
        self.accum=torch.zeros_like(self.times)
        self.step_slots={"decode1":0,"decode2":1,"extend":2,"prefill":3,"selection":4,"compact_indices":5,"selection_prefill":6,"compact_prefill":7}

    def stamp(self,name,begin):
        if self.profile:
            _stamp[(1,)](self.times,self.counts,self.accum,self.step_slots[name],begin,num_warps=1)

    @torch.inference_mode()
    def start(self):
        from study import save_json
        if self.profile and self.label and self.old is not None:
            ms=self.accum.cpu().tolist()
            counts=self.counts.cpu().tolist()
            save_json(self.folder/("profile-"+self.label+".json"),dict(
                kernel_ranges={k:dict(calls=counts[i],milliseconds=ms[i]/1e6) for k,i in self.step_slots.items()},
                refreshes=self.measured_refresh,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        self.refreshed=-1
        self.refresh_count=0
        self.next_refresh=0
        self.audit_refresh=[]
        self.measured_refresh=[]
        if self.old is not None and self.arm=="D":
            self.old.copy_(torch.arange(2048,device=self.old.device,dtype=self.old.dtype))
            if self.by_head is not None: self.by_head.copy_(self.old.expand_as(self.by_head))
        if self.old is not None and self.profile:
            self.counts.zero_()
            self.accum.zero_()
            torch.cuda.reset_peak_memory_stats()
        label=self.folder/"sample"
        self.label=label.read_text().strip() if (self.profile or self.audit) and label.is_file() else None

    @torch.inference_mode()
    def refresh(self,locations,cache,n,queries=None):
        # RIFT-dyn, Eq. (2): a separate score for each KV head.
        if self.arm!="D" or n<=4096 or n<self.next_refresh: return
        t=time.perf_counter()
        timing_slot="selection_prefill" if queries is not None else "selection"
        self.stamp(timing_slot,True)
        prefill=queries is not None
        count=n+int(prefill)
        absolute=torch.arange(count-OBSERVERS,count,device=cache.device)
        if not prefill:
            torch._assert_async(torch.all(self.tags[absolute%OBSERVERS]==absolute),"rescoring stale draft queries")
            queries=self.ring.index_select(0,absolute%OBSERVERS)
        from ranking import select_blocks
        best=select_blocks(queries,cache,locations[:count],n,absolute,self.scale)
        if self.by_head is None:
            self.by_head=best.to(torch.int32)
        else:
            self.by_head.copy_(best)
        self.old.copy_(best[0])
        self.stamp(timing_slot,False)
        old=self.refreshed
        self.refreshed=n
        self.next_refresh=(n+INTERVAL if old<0 else self.next_refresh+INTERVAL*(1+(n-self.next_refresh)//INTERVAL))
        if self.profile:
            torch.cuda.synchronize()
            self.measured_refresh.append(dict(history=n,phase=timing_slot,ms_including_host_and_sync=1000*(time.perf_counter()-t),previous=old))
        self.refresh_count+=1
        receipt=dict(history=n,previous=old,next_due=self.next_refresh,observers=OBSERVERS,
                     query_heads=queries.shape[1],kv_heads=cache.shape[1],block_size=128,
                     old_limit_exclusive=n-RECENT,first_query=count-OBSERVERS,last_query=count-1,scan_keys=count)
        if self.audit and self.label:
            self.audit_refresh.append(dict(**receipt,selected_unique=int(best[0].unique().numel())))
        if self.audit or self.refresh_count<=2 or self.refresh_count%32==0:
            from study import save_json
            pointer=self.folder/"current-unit"
            destination=Path(pointer.read_text().strip()) if pointer.is_file() else self.folder/("selection-"+str(self.label or "warm"))
            save_json(destination/f"refresh-{self.refresh_count:04d}.json",
                      dict(**receipt,selected_early_by_kv_head=best.cpu().tolist()))

    def worker_refresh(self,worker,batch):
        if self.arm!="D" or self.old is None: return
        n=int(batch.seq_lens_cpu[0]) if batch.seq_lens_cpu is not None else int(batch.seq_lens[0].item())
        if n<=4096 or (self.refreshed>=0 and n<self.next_refresh): return
        req=batch.req_pool_indices.reshape(-1)[:1].to(torch.long)
        mapping=worker.req_to_token_pool.req_to_token.index_select(0,req)[0]
        self.refresh(mapping,self.cache,n)

    def select(self,backend,path,ptr,full,suffix):
        if self.arm not in ("C","D"):
            if self.audit:self.passed[path]=(ptr,full,ptr,full,None,suffix)
            return ptr,full
        if not hasattr(backend,"_rift_buffers"):
            backend._rift_buffers={}
        if path not in backend._rift_buffers:
            backend._rift_buffers[path]=(ptr.new_zeros(2),full.new_empty(4096+suffix),
                        full.new_empty(4096+suffix) if self.audit else self.old)
        short,chosen,logical=backend._rift_buffers[path]
        self.stamp("compact_prefill" if path=="prefill" else "compact_indices",True)
        _compact[(triton.cdiv(4096+suffix,128),)](full,ptr,self.old,chosen,short,logical,
                          suffix,self.arm=="D",self.audit,128)
        self.stamp("compact_prefill" if path=="prefill" else "compact_indices",False)
        if self.audit:self.passed[path]=(ptr,full,short,chosen,logical,suffix)
        return short,chosen

    def dispatch(self,fn,backend,args,kwargs,q,layer,fb,path):
        self.setup(q,layer)
        assert backend.page_size==1 and backend.enable_deterministic and fb.batch_size==1
        key=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        vbuf=backend.token_to_kv_pool.get_value_buffer(layer.layer_id)
        assert q.dtype==key.dtype==vbuf.dtype==torch.bfloat16
        self.cache=key
        if self.arm=="D" and self.by_head is None:
            self.by_head=self.old.expand(key.shape[1],-1).clone()
        m=backend.forward_metadata
        if path=="prefill":
            n=q.shape[0]
            self.initial=n
            # This is after the native cache write. Real absolute RoPE is already in q/key.
            if self.arm=="D":
                observation=min(OBSERVERS,n)
                recent=q.reshape(n,layer.tp_q_head_num,layer.qk_head_dim)[-observation:]
                absolute=torch.arange(n-observation,n,device=q.device)
                self.ring.index_copy_(0,absolute%OBSERVERS,recent)
                self.tags.index_copy_(0,absolute%OBSERVERS,absolute)
                locations=fb.out_cache_loc
                self.refresh(locations,key,n-1,recent)
            if n>4096:
                reference=None
                if self.arm=="B" and self.audit and self.label=="long":
                    whole=fn(backend,*args,**kwargs)
                    reference=whole[-1:].clone()
                # Single-layer MTP consumes only its last prefill hidden state (CaptureHiddenMode.LAST).
                # Write ALL KVs above. Compute the one consumed attention row against the selected
                # prefix plus its causal self position; write finite zeros for unused rows.
                original_q,original_o=args[:2]
                o=original_o.zero_()
                reduced=copy(fb)
                reduced.extend_seq_lens=torch.ones(1,dtype=torch.int32,device=q.device)
                reduced.extend_start_loc=torch.zeros_like(reduced.extend_seq_lens)
                reduced.out_cache_loc=fb.out_cache_loc[-1:]
                clone=copy(m)
                clone.qo_indptr=torch.arange(2,device=q.device,dtype=torch.int32)
                clone.max_extend_len=1
                clone.out_cache_loc_full_physical=None
                ptr=torch.tensor([0,n-1],device=q.device,dtype=torch.int32)
                clone.kv_indptr,clone.kv_indices=self.select(backend,path,ptr,fb.out_cache_loc[:-1],0)
                if self.arm=="D" and key.shape[1]>1:
                    from working_kv import attend
                    reduced_args=(original_q[-1:],o[-1:],layer,reduced,*args[4:])
                    attend(self,fn,backend,reduced_args,kwargs,original_q[-1:],layer,reduced,path,
                           ptr,fb.out_cache_loc[:-1],0,clone)
                    return o
                backend.forward_metadata=clone
                try:
                    self.stamp(path,True)
                    fn(backend,original_q[-1:],o[-1:],layer,reduced,*args[4:],**kwargs)
                    self.stamp(path,False)
                finally: backend.forward_metadata=m
                if reference is not None:
                    from study import save_json
                    err=float(torch.linalg.vector_norm(o[-1:].float()-reference.float())/
                              torch.linalg.vector_norm(reference.float()).clamp_min(1e-12))
                    save_json(self.folder/"full-prefill-parity.json",dict(
                        selected_output_relative_l2=err,output_exact=torch.equal(o[-1:],reference),
                        full_kv_slots=n,common_last_query_fast_path=True))
                    assert err<=0.005
                return o
            self.stamp(path,True)
            result=fn(backend,*args,**kwargs)
            self.stamp(path,False)
            return result
        suffix=int(path[-1]) if path.startswith("decode") else 0
        if path=="extend" and self.arm=="D":
            inputs=q.reshape(q.shape[0],-1)
            _observe_queries[(inputs.shape[0],triton.cdiv(inputs.shape[1],256))](
                inputs,self.ring,self.tags,m.kv_indptr,fb.spec_info.num_accept_tokens,inputs.shape[1],256)
        short,chosen=self.select(backend,path,m.kv_indptr,m.kv_indices,suffix)
        clone=copy(m)
        clone.kv_indptr,clone.kv_indices=short,chosen
        if suffix and self.arm in ("C","D"):
            clone.num_kv_splits=torch.empty_like(m.num_kv_splits)
            backend.get_num_kv_splits(clone.num_kv_splits,short[1:2])
            clone.num_kv_splits=torch.where(m.kv_indptr[1:2]-suffix<=4096,m.num_kv_splits,clone.num_kv_splits)
        if self.arm=="D" and key.shape[1]>1:
            from working_kv import attend
            return attend(self,fn,backend,args,kwargs,q,layer,fb,path,m.kv_indptr,m.kv_indices,suffix,clone)
        backend.forward_metadata=clone
        try:
            self.stamp(path,True)
            result=fn(backend,*args,**kwargs)
            self.stamp(path,False)
            return result
        finally:backend.forward_metadata=m

    def inspect(self,paths):
        if not self.audit or not self.label: return
        from study import save_json
        for path in paths:
            if path not in self.passed: continue
            ptr,full,short,chosen,logical,suffix=self.passed[path]
            n=int(ptr[1].item())
            self.audit_history=n-suffix
            suffix_tag=("-refresh"+str(self.refreshed) if self.arm=="D" and self.refreshed>self.initial else "")
            if n-suffix>4096: suffix_tag+="-budget"
            evidence_key=(self.label,path,suffix_tag)
            if evidence_key in self.last_sample:continue
            j=int(short[1].item())
            if n<8:continue
            positions=torch.arange(j,device=full.device) if logical is None else logical[:j].long()
            # The SGLang graph exposes a capture-time narrow view of a much larger
            # persistent index allocation. Its CUDA kernels use indptr at replay.
            def runtime_view(t,length):
                assert t.stride(0)==1 and length+t.storage_offset()<=t.untyped_storage().nbytes()//t.element_size()
                return t.as_strided((length,),(1,),t.storage_offset())
            full=runtime_view(full,n)
            actual=runtime_view(chosen,j)
            assert n>=j and 0<=int(positions.min())<=int(positions.max())<n,(path,n,j,positions[:8].tolist())
            assert torch.equal(full.index_select(0,positions).long(),actual.long()),(path,n,j)
            assert torch.all(positions[1:]>positions[:-1]).item()
            h=n-suffix
            expected=min(h,4096) if self.arm in ("C","D") else h
            assert j==expected+suffix
            if self.arm=="C" and h>4096: assert int(positions[0])==h-4096
            if self.arm=="D" and h>4096:
                assert int(positions[2047])<h-2048 and int(positions[2048])==h-2048
            p=positions.cpu().tolist()
            per_head_reads=None
            if self.arm=="D" and self.cache.shape[1]>1 and (path!="prefill" or h>4096):
                original,per_head,phys,work,source,work_v,source_v=self.gqa_audit[path]
                per_head_reads=[]
                for head in range(per_head.shape[0]):
                    logical_head=per_head[head,:j].long()
                    assert torch.all(logical_head[1:]>logical_head[:-1]).item()
                    indices=runtime_view(original,n).index_select(0,logical_head)
                    assert torch.equal(indices,phys[head,:j])
                    # Check every committed K and V supplied to native attention,
                    # including all four independent masks. Private proposals
                    # can be overwritten by a later speculative substep.
                    committed_indices=indices[:expected].long()
                    assert torch.equal(work[:expected,head],source[:,head].index_select(0,committed_indices))
                    assert torch.equal(work_v[:expected,head],source_v[:,head].index_select(0,committed_indices))
                    per_head_reads.append(dict(kv_head=head,verified_keys=expected,verified_values=expected,
                        logical_sha256=hashlib.sha256(logical_head[:expected].cpu().numpy().tobytes()).hexdigest()))
                    if h>4096:
                        assert torch.equal(logical_head[:2048],self.by_head[head].long())
                        assert int(logical_head[2048])==h-2048
            self.last_sample[evidence_key]=True
            save_json(self.folder/f"reads-{self.label}-{path}{suffix_tag}.json",dict(history=h,
                visible_history=expected,private_suffix=suffix,physical_ids_verified=True,per_head_reads=per_head_reads,absolute_positions=p,
                index_sha256=hashlib.sha256(actual.detach().cpu().numpy().tobytes()).hexdigest(),
                keep_full_cache=True,refreshes=self.audit_refresh,extra_extend_width=4 if path=="extend" else 0))
