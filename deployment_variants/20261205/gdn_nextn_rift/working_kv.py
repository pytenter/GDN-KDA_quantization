"""Present per-KV-head RIFT lists to Qwen's original batch-one Triton attention kernel."""
from copy import copy
import torch
import triton
import triton.language as tl


@triton.jit
def _gather(K,V,Seq,Ptr,Tail,Old,WK,WV,Logical,Physical,
            KS0:tl.constexpr,KS1:tl.constexpr,VS0:tl.constexpr,VS1:tl.constexpr,
            H:tl.constexpr,D:tl.constexpr,SUFFIX:tl.constexpr,EXTRA:tl.constexpr,
            AUDIT:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    h=tl.program_id(1)
    col=tl.arange(0,D)
    total=tl.load(Ptr+1)
    history=tl.maximum(0,total-SUFFIX)
    kept=tl.minimum(history,4096)
    short=kept+SUFFIX
    old=tl.load(Old+h*2048+i,i<2048,0)
    logical=tl.where(history<=4096,i,tl.where(i<2048,old,history-4096+i))
    logical=tl.where(i>=kept,history+i-kept,logical)
    inprefix=i<short
    loc=tl.load(Seq+logical,inprefix,0)
    if EXTRA:
        tail=tl.load(Tail+i-short,(i>=short)&(i<short+EXTRA),0)
        loc=tl.where(i>=short,tail,loc)
    valid=i<short+EXTRA
    ko=loc[:,None]*KS0+h*KS1+col[None,:]
    vo=loc[:,None]*VS0+h*VS1+col[None,:]
    dst=(i[:,None]*H+h)*D+col[None,:]
    tl.store(WK+dst,tl.load(K+ko,valid[:,None],0),valid[:,None])
    tl.store(WV+dst,tl.load(V+vo,valid[:,None],0),valid[:,None])
    if AUDIT:
        tl.store(Logical+h*(4096+SUFFIX+EXTRA)+i,logical,inprefix)
        tl.store(Physical+h*(4096+SUFFIX+EXTRA)+i,loc,inprefix)


class WorkingPool:
    def __init__(self,base,k,v):
        self.base,self.k,self.v=base,k,v
    def get_key_buffer(self,layer): return self.k
    def get_value_buffer(self,layer): return self.v
    def __getattr__(self,name): return getattr(self.base,name)


def attend(sel,fn,backend,args,kwargs,q,layer,fb,path,ptr,full,suffix,clone):
    """All dense cache writes address physical slots in the original pool."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    pool=backend.token_to_kv_pool
    m=backend.forward_metadata
    k=pool.get_key_buffer(layer.layer_id)
    v=pool.get_value_buffer(layer.layer_id)
    assert k.shape[1:]==v.shape[1:]==(4,256) and layer.k_scale is None and layer.v_scale is None
    assert k.stride(-1)==v.stride(-1)==1 and layer.sliding_window_size in (None,-1)
    if suffix:
        assert len(args) in (5,6)
        write=args[5] if len(args)==6 else kwargs.get("save_kv_cache",True)
        args=args[:5]
        if write:
            loc=KVWriteLoc(fb.out_cache_loc,m.swa_out_cache_loc,full_loc=m.out_cache_loc_full_physical)
            backend._set_kv_buffer(fb,layer,loc,args[1],args[2],None,None)
        kwargs=dict(kwargs,save_kv_cache=False)
    extra=0 if suffix else q.shape[0]
    tail=fb.out_cache_loc if clone.out_cache_loc_full_physical is None else clone.out_cache_loc_full_physical
    size=4096+suffix+extra
    slots=getattr(backend,"_qwen_rift_work",None)
    if slots is None:
        slots=backend._qwen_rift_work={}
    if (path,size) not in slots:
        slots[path,size]=(k.new_empty(size,4,256),v.new_empty(size,4,256),
                          torch.arange(size,dtype=full.dtype,device=q.device),
                          full.new_empty(4,size) if sel.audit else full.new_empty(1),
                          full.new_empty(4,size) if sel.audit else full.new_empty(1))
    wk,wv,virtual,logical,physical=slots[path,size]
    _gather[(triton.cdiv(size,8),4)](k,v,full,ptr,tail,sel.by_head,wk,wv,logical,physical,
                k.stride(0),k.stride(1),v.stride(0),v.stride(1),4,256,suffix,extra,sel.audit,8)
    if sel.audit:
        if not hasattr(sel,"gqa_audit"): sel.gqa_audit={}
        sel.gqa_audit[path]=(full,logical,physical,wk,k,wv,v)
    clone.kv_indices=virtual
    if extra:
        clone.out_cache_loc_full_physical=clone.kv_indptr[1:2]+virtual[:extra]
    backend.token_to_kv_pool=WorkingPool(pool,wk,wv)
    backend.forward_metadata=clone
    try:
        return fn(backend,*args,**kwargs)
    finally:
        backend.token_to_kv_pool=pool
        backend.forward_metadata=m
