"""Experimental ranking features. Draft attention always reads the original MLA pool."""
from pathlib import Path
import os

import torch

LATENT=512
ROPE=64
REDUCED=64
DEPTH=4
CALIBRATION=[]
STATE=None
ARM=None
PHASE=None
RANK_EVIDENCE=[]

def index_info(loc):
    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
    return unwrap_write_loc(loc)[0]

class LowRank:
    def __init__(self,trace):
        self.trace=trace
        root=Path(os.environ["SPEED_RUN_ROOT"])
        self.projection=torch.load(root/"projection.pt",weights_only=True,map_location="cpu").to("cuda",torch.bfloat16)
        assert self.projection.shape==(LATENT,REDUCED)
        self.storage=None
        self.pointer=None
        self.overlaps=[]
        self.throughput_clock=None

    def identify(self,backend,layer):
        cache=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        if self.storage is None:
            assert cache.ndim==3 and cache.shape[1:]==(1,LATENT+ROPE) and cache.dtype==torch.bfloat16
            assert layer.qk_head_dim==LATENT+ROPE
            self.storage=torch.empty((cache.shape[0],1,REDUCED+ROPE),device=cache.device,dtype=cache.dtype)
            self.pointer=cache.data_ptr()
            if self.trace:
                self.throughput_clock=torch.zeros(3,device=cache.device,dtype=torch.int64)
        else:
            assert cache.data_ptr()==self.pointer

    def store(self,cache,loc,latent,rope):
        if self.storage is None or cache.data_ptr()!=self.pointer:
            return
        assert latent.dtype==rope.dtype==self.storage.dtype and loc.ndim==1
        if self.throughput_clock is not None:
            mark(self.throughput_clock,True)
        projected=latent.reshape(-1,LATENT) @ self.projection
        out=torch.cat((projected,rope.reshape(-1,ROPE)),dim=-1)
        self.storage[:,0].index_copy_(0,loc.to(torch.long),out)
        if self.throughput_clock is not None:
            mark(self.throughput_clock,False)

class TargetGuide:
    def __init__(self,trace):
        self.trace=trace
        self.last=None
        self.evidence=[]
        self.clock=None
        self.expected_layer=23

    def stage(self,backend,q,layer,batch):
        if int(layer.layer_id)!=self.expected_layer:
            return
        assert q.shape[0]==DEPTH and layer.qk_head_dim==LATENT+ROPE and batch.positions.numel()==DEPTH
        self.target_cache=backend.token_to_kv_pool.get_key_buffer(layer.layer_id)
        assert self.target_cache.dtype==q.dtype==torch.bfloat16 and self.target_cache.shape[1:]==(1,LATENT+ROPE)
        self.target_map=backend.req_to_token
        query=q.reshape(DEPTH,layer.tp_q_head_num,layer.qk_head_dim)
        if self.last is None:
            self.last=torch.empty_like(query[:1])
            self.query_pos=torch.empty((1,),dtype=torch.long,device=q.device)
            self.request=torch.empty((1,),dtype=torch.long,device=q.device)
            self.chosen_row=torch.empty((1,),dtype=torch.long,device=q.device)
            self.consumed=torch.empty((1,),dtype=torch.long,device=q.device)
            if self.trace:
                self.clock=torch.zeros(3,device=q.device,dtype=torch.int64)
        self.staged=(query,batch.positions,batch.req_pool_indices,backend.forward_metadata.kv_indptr)
        self.scale=float(layer.scaling)

    def commit(self,index,request):
        assert self.staged is not None and index.numel()==1
        query,positions,req,kv_pointer=self.staged
        if self.clock is not None:
            mark(self.clock,True)
        _commit_query[(1,)](query,positions,req,kv_pointer,index,self.last,self.query_pos,
                            self.request,self.chosen_row,self.consumed,query.shape[1]*query.shape[2],
                            triton.next_power_of_2(self.last.numel()),num_warps=8)
        if self.clock is not None:
            mark(self.clock,False)

    def rank(self,reference,queries,cache,locations,history,positions,scale):
        assert self.last is not None and self.target_cache.data_ptr()!=cache.data_ptr()
        torch._assert_async(((self.chosen_row>=0)&(self.chosen_row<DEPTH)&
                            (self.query_pos==self.consumed-1)&(self.consumed==history)).all(),
                            "F must use the last accepted target verify input, excluding the bonus output")
        target_slots=self.target_map[self.request,torch.arange(history,device=self.request.device)]
        selected=reference(self.last,self.target_cache,target_slots,history,self.query_pos,self.scale)
        if PHASE=="qual":
            self.evidence.append(dict(history=history,verify_row=int(self.chosen_row.item()),
                target_query_position=int(self.query_pos.item()),target_layer=self.expected_layer,
                target_map_is_distinct_cache=True, returned_indices_are_logical=True))
        return selected

@torch.inference_mode()
def report():
    if isinstance(STATE,LowRank) and STATE.storage is not None:
        info=dict(extra_cache_bytes=STATE.storage.numel()*STATE.storage.element_size(),
                  projection_bytes=STATE.projection.numel()*STATE.projection.element_size(),
                  low_rank_overlap=STATE.overlaps[:])
        STATE.overlaps.clear()
        if STATE.throughput_clock is not None:
            _,calls,ns=STATE.throughput_clock.tolist()
            info.update(projection_store_calls=calls,projection_store_ms=ns/1.e6)
            STATE.throughput_clock.zero_()
        return info
    if isinstance(STATE,TargetGuide):
        info=dict(target_refresh=STATE.evidence[:])
        STATE.evidence.clear()
        if STATE.clock is not None:
            _,calls,ns=STATE.clock.tolist()
            info.update(target_row_commit_calls=calls,target_row_commit_ms=ns/1.e6)
            STATE.clock.zero_()
        return info
    if PHASE=="qual":
        return dict(target_refresh=[])
    return {}

def rank(reference,queries,cache,locations,history,positions,scale,prefill):
    if PHASE=="calibrate" and prefill and len(CALIBRATION)<2:
        loc=locations[::max(1,locations.numel()//2048)].long()[:2048]
        CALIBRATION.append((queries[..., :LATENT].float().reshape(-1,LATENT).clone(),
                            cache.index_select(0,loc)[..., :LATENT].float().reshape(-1,LATENT)))
        if len(CALIBRATION)==2:
            fit_projection(queries.device)
    if ARM=="E":
        assert STATE.storage is not None and cache.data_ptr()==STATE.pointer
        latent=queries[..., :LATENT].reshape(-1,LATENT) @ STATE.projection
        q=torch.cat((latent.reshape(*queries.shape[:-1],REDUCED),queries[...,LATENT:]),dim=-1)
        if PHASE=="qual":
            source=cache.index_select(0,locations.long())
            expected=source[..., :LATENT].reshape(-1,LATENT) @ STATE.projection
            got=STATE.storage.index_select(0,locations.long())
            torch.testing.assert_close(got[..., :REDUCED].reshape_as(expected),expected,rtol=0.016,atol=0.006)
            torch.testing.assert_close(got[..., REDUCED:],source[..., LATENT:],rtol=0,atol=0)
        chosen=reference(q,STATE.storage,locations,history,positions,scale)
        if PHASE=="qual":
            baseline=reference(queries,cache,locations,history,positions,scale)
            block_match=torch.isin(chosen[0]//128,baseline[0]//128)
            token_match=torch.isin(chosen[0],baseline[0])
            STATE.overlaps.append(dict(history=history,prefill=prefill,
                old_positions_in_same_block_fraction=block_match.float().mean().item(),
                old_token_overlap=token_match.float().mean().item(),
                unique_128_token_block_overlap=(torch.isin((chosen[0]//128).unique(),
                                                (baseline[0]//128).unique()).float().mean().item())))
        return chosen
    if ARM=="F" and not prefill:
        answer=STATE.rank(reference,queries,cache,locations,history,positions,scale)
        if PHASE=="qual":
            RANK_EVIDENCE.append(dict(history=history,source="last_accepted_target_query",queries=1))
    else:
        answer=reference(queries,cache,locations,history,positions,scale)
        if PHASE=="qual":
            assert queries.shape[0]==64 and positions.numel()==64
            seen=positions.tolist()
            assert seen==list(range(history+int(prefill)-64,history+int(prefill)))
            RANK_EVIDENCE.append(dict(history=history,source="draft_prefill_queries" if prefill else
                "committed_draft_queries",queries=queries.shape[0],first_query=seen[0],last_query=seen[-1]))
    return answer

@torch.inference_mode(False)
@torch.enable_grad()
def fit_projection(device):
    # Fit a shared orthonormal subspace against latent dot products from
    # real draft Q/K, with the second RULER prompt held out from the fit.
    q,k=CALIBRATION[0]
    q=q.detach().clone()
    k=k.detach().clone()
    q=q/q.square().mean().sqrt().clamp_min(1.e-6)
    k=k/k.square().mean().sqrt().clamp_min(1.e-6)
    covariance=q.T @ q/q.shape[0] + k.T @ k/k.shape[0]
    _,vectors=torch.linalg.eigh(covariance)
    init=vectors[:,-REDUCED:].contiguous()
    u=init.detach().clone().requires_grad_(True)
    optimizer=torch.optim.Adam([u],lr=0.005)
    expected=(q @ k.T).detach()
    denominator=expected.square().mean()
    for _ in range(64):
        optimizer.zero_grad(set_to_none=True)
        basis,_=torch.linalg.qr(u,mode="reduced")
        error=((q@basis) @ (k@basis).T - expected).square().mean()/denominator
        error.backward()
        optimizer.step()
    with torch.no_grad():
        basis,_=torch.linalg.qr(u,mode="reduced")
        basis=basis.to(torch.bfloat16)
        measures=[]
        for a,b in CALIBRATION:
            full=a @ b.T
            aproj=a.to(torch.bfloat16) @ basis
            bproj=b.to(torch.bfloat16) @ basis
            score=(aproj.float() @ bproj.float().T)
            measures.append(dict(q_rows=len(a),key_rows=len(b),
                                 scores_relative_l2=((full-score).norm()/full.norm()).item()))
        root=Path(os.environ["SPEED_RUN_ROOT"])
        torch.save(basis.cpu(),root/"projection.pt")
        from study import save_json
        save_json(root/"projection-fit.json",dict(method="shared 64D orthonormal dot-product least squares",
             optimizer="Adam lr 0.005, 64 steps, covariance initial basis",embedding="512+64 to 64+64, BF16",
             fit=measures[0],heldout=measures[1]))
    CALIBRATION.clear()

def install(arm,phase):
    global STATE,ARM,PHASE
    ARM,PHASE=arm,phase
    trace=phase in ("qual","diagnostic")
    if arm in ("C","D"):
        return
    if arm=="E":
        STATE=LowRank(trace)
    else:
        STATE=TargetGuide(trace)

def bind():
    if ARM not in ("E","F"):
        return
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend as Backend
    if ARM=="E":
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        for method in ("forward_decode","forward_extend"):
            original=getattr(Backend,method)
            def identify(self,q,k,v,layer,forward_batch,*args,_fn=original,**kwargs):
                if self.is_draft_runner:
                    STATE.identify(self,layer)
                return _fn(self,q,k,v,layer,forward_batch,*args,**kwargs)
            setattr(Backend,method,identify)
        normal=MLATokenToKVPool.set_kv_buffer
        def store(self,layer,loc_info,cache_k,cache_v,layer_id_override=None):
            result=normal(self,layer,loc_info,cache_k,cache_v,layer_id_override=layer_id_override)
            if STATE.storage is not None:
                layer_id=layer.layer_id if layer_id_override is None else layer_id_override
                cache=self.get_key_buffer(layer_id)
                if cache.data_ptr()==STATE.pointer:
                    STATE.store(cache,index_info(loc_info),cache_k[..., :LATENT],cache_k[..., LATENT:])
            return result
        MLATokenToKVPool.set_kv_buffer=store
        mla=MLATokenToKVPool.set_mla_kv_buffer
        def store_mla(self,layer,loc,latent,rope,layer_id_override=None):
            result=mla(self,layer,loc,latent,rope,layer_id_override=layer_id_override)
            if STATE.storage is not None:
                layer_id=layer.layer_id if layer_id_override is None else layer_id_override
                STATE.store(self.get_key_buffer(layer_id),loc,latent,rope)
            return result
        MLATokenToKVPool.set_mla_kv_buffer=store_mla
    else:
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
        import spec_adapter
        verify=Backend._forward_extend_unified
        def stage(self,q,o,layer,fb,*args,**kwargs):
            if not self.is_draft_runner and fb.forward_mode.is_target_verify():
                STATE.stage(self,q,layer,fb)
            return verify(self,q,o,layer,fb,*args,**kwargs)
        Backend._forward_extend_unified=stage
        accept=HybridLinearAttnBackend.update_mamba_state_after_mtp_verify
        def commit(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,model,req_pool_indices=None):
            output=accept(self,last_correct_step_indices,mamba_track_indices,mamba_steps_to_track,model,req_pool_indices)
            if spec_adapter.MANAGER is not None and self.linear_attn_backend.req_to_token_pool is spec_adapter.MANAGER.pool:
                STATE.commit(last_correct_step_indices,req_pool_indices)
            return output
        HybridLinearAttnBackend.update_mamba_state_after_mtp_verify=commit

import triton
import triton.language as tl

@triton.jit
def _commit_query(Stage,Positions,Request,Length,Index,Out,OutPos,OutReq,OutRow,OutLen,
                  DIM:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.load(Index).to(tl.int32)
    base=tl.load(Length+1)
    lane=tl.arange(0,BLOCK)
    valid=(row>=0)&(row<4)
    values=tl.load(Stage+row*DIM+lane,(lane<DIM)&valid,other=0)
    tl.store(Out+lane,values,lane<DIM)
    tl.store(OutPos,tl.load(Positions+row,valid,other=-1))
    tl.store(OutReq,tl.load(Request))
    tl.store(OutRow,row)
    tl.store(OutLen,base+row+1)

@triton.jit
def mark_kernel(out,BEGIN:tl.constexpr):
    now=tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;",constraints="=l",args=[],
                                 dtype=tl.int64,is_pure=False,pack=1)
    if BEGIN:
        tl.store(out,now)
    else:
        tl.store(out+1,tl.load(out+1)+1)
        tl.store(out+2,tl.load(out+2)+now-tl.load(out))

def mark(clock,begin):
    mark_kernel[(1,)](clock,begin,num_warps=1)

