"""Read only the logical committed FP32 ReplaySSM state."""

from time import perf_counter

import torch
import triton
import triton.language as tl


@triton.jit
def committed(Checkpoint, RawK, RawV, Gates, Beta, Write, Origin,
              Layers, Heads, Queries, Out, Norm, slot,
              SL:tl.constexpr, SS:tl.constexpr, RL:tl.constexpr, RS:tl.constexpr,
              VL:tl.constexpr, VS:tl.constexpr, GL:tl.constexpr, GS:tl.constexpr,
              BL:tl.constexpr, BS:tl.constexpr,
              NK:tl.constexpr, HV:tl.constexpr, K:tl.constexpr, V:tl.constexpr,
              L:tl.constexpr, BV:tl.constexpr, R:tl.constexpr):
    piece=tl.program_id(0)
    pair=tl.program_id(1)
    layer=tl.load(Layers+pair)
    vh=tl.load(Heads+pair)
    kh=vh//(HV//NK)
    u=tl.arange(0,K)
    v=piece*BV+tl.arange(0,BV)
    address=Checkpoint+layer*SL+slot*SS+(vh*V+v[None,:])*K+u[:,None]
    h=tl.load(address).to(tl.float32)
    count=tl.load(Write+slot)
    start=tl.load(Origin+slot)
    for tick in range(count):
        ring=(start+tick)&(L-1)
        k=tl.load(RawK+layer*RL+slot*RS+(kh*L+ring)*K+u).to(tl.float32)
        x=tl.load(RawV+layer*VL+slot*VS+(vh*L+ring)*V+v).to(tl.float32)
        g=tl.load(Gates+layer*GL+slot*GS+vh*L+ring).to(tl.float32)
        b=tl.load(Beta+layer*BL+slot*BS+vh*L+ring).to(tl.float32)
        k=k/tl.sqrt(tl.sum(k*k)+1e-6)
        h*=tl.exp(g)
        x-=tl.sum(h*k[:,None],0)
        x*=b
        h+=k[:,None]*x[None,:]
    if R:
        for i in tl.static_range(R):
            q=tl.load(Queries+(pair*R+i)*K+u)
            read=tl.sum(h*q[:,None],0)
            tl.store(Out+(pair*V+v)*R+i,read)
        tl.store(Norm+pair*(V//BV)+piece,tl.sum(tl.sum(h*h,0),0))
    else:
        tl.store(Out+(pair*V+v[None,:])*K+u[:,None],h)


class Ring:
    """Validated views into the physical checkpoint and raw replay records."""

    def __init__(self,pool):
        cache=pool.mamba_cache
        self.checkpoint=cache.temporal
        self.buffers=tuple(getattr(cache,"replayssm_"+k) for k in ("rawk","rawv","g","beta"))
        self.write=pool.replayssm_write_pos
        self.origin=pool.replayssm_cache_base
        self.nl,slots,self.hv,self.v,self.k=self.checkpoint.shape
        rawk,rawv,g,beta=self.buffers
        _,_,self.nk,self.ring,_=rawk.shape
        assert self.ring==pool.linear_replayssm_cache_len==16 and not pool.replayssm_spec_fold
        assert self.checkpoint.dtype==g.dtype==beta.dtype==torch.float32
        assert rawk.dtype==rawv.dtype==torch.bfloat16
        assert self.hv%self.nk==0 and (self.k,self.v)==(128,128)
        assert rawk.shape==(self.nl,slots,self.nk,16,self.k)
        assert rawv.shape==(self.nl,slots,self.hv,16,self.v)
        assert g.shape==beta.shape==(self.nl,slots,self.hv,16)
        assert all(t.stride()[-1]==1 for t in (self.checkpoint,*self.buffers))
        self.device=self.checkpoint.device
        self.all_layers=torch.arange(self.nl,device=self.device,dtype=torch.int32).repeat_interleave(self.hv)
        self.all_heads=torch.arange(self.hv,device=self.device,dtype=torch.int32).repeat(self.nl)

    def indices(self,layer_heads):
        l,h=zip(*layer_heads,strict=True)
        return (torch.tensor(l,dtype=torch.int32,device=self.device),
                torch.tensor(h,dtype=torch.int32,device=self.device))

    def read(self,slot,indices=None,query=None):
        l,h=(self.all_layers,self.all_heads) if indices is None else indices
        pairs=l.numel()
        r=0 if query is None else query.shape[1]
        if r:
            assert query.is_contiguous() and query.dtype==torch.float32
            assert query.shape==(pairs,r,self.k)
        out=torch.empty((pairs,self.v,r if r else self.k),device=self.device,dtype=torch.float32)
        norm=torch.empty((pairs,self.v//32),device=self.device,dtype=torch.float32) if r else out
        committed[(self.v//32,pairs)](
            self.checkpoint,*self.buffers,self.write,self.origin,l,h,
            out if query is None else query,out,norm,slot,
            *[stride for t in (self.checkpoint,*self.buffers) for stride in t.stride()[:2]],
            self.nk,self.hv,self.k,self.v,self.ring,32,r,num_warps=1,
        )
        return out,norm

    def bank(self,slot,q,key_basis,value_basis):
        logical,_=self.read(slot)
        rms=logical.square().mean((-2,-1)).sqrt()
        q=q.float().repeat_interleave(self.hv//self.nk,dim=1).reshape(-1,self.k)
        unit=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()
        raw=torch.bmm(logical,unit.unsqueeze(-1)).squeeze(-1)
        # Exact projected features for all later learned queries confined to this bank.
        bank=value_basis.T@(logical@key_basis)
        r2=raw@value_basis
        return (bank.reshape(self.nl,self.hv,*bank.shape[-2:]),
                rms.reshape(self.nl,self.hv),r2.reshape(self.nl,self.hv,-1))

    def torch_reference(self,slot,layer,head):
        state=self.checkpoint[layer,slot,head].clone()
        rawk,rawv,g,beta=self.buffers
        n,base=self.write[slot].item(),self.origin[slot].item()
        for t in range(n):
            i=(base+t)%self.ring
            k=rawk[layer,slot,head//(self.hv//self.nk),i].float()
            k=k/(k.square().sum()+1e-6).sqrt()
            decayed=state*g[layer,slot,head,i].exp()
            v=rawv[layer,slot,head,i].float()
            update=beta[layer,slot,head,i]*(v-(decayed*k).sum(-1))
            state=decayed+update[:,None]*k[None,:]
        return state


def errors(ref,other):
    delta=(ref-other).abs()
    return dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),
                l2_relative=float(delta.norm()/ref.norm().clamp_min(1e-12)),
                cosine=float(torch.nn.functional.cosine_similarity(ref.flatten(),other.flatten(),dim=0)))


def benchmark(fn,repeat=32):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    pre=torch.cuda.memory_allocated()
    start.record()
    for _ in range(repeat):
        result=fn()
    end.record()
    end.synchronize()
    device_ms=start.elapsed_time(end)/repeat
    peak=torch.cuda.max_memory_allocated()-pre
    del result
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value=fn()
    graph.replay()
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeat):
        graph.replay()
    end.record()
    end.synchronize()
    graph_ms=start.elapsed_time(end)/repeat
    t0=perf_counter()
    for _ in range(repeat):
        graph.replay()
        check=value if torch.is_tensor(value) else value[0]
        check.flatten()[:1].cpu()
    host_ms=(perf_counter()-t0)*1000/repeat
    return dict(device_ms=device_ms,graph_ms=graph_ms,sync_wall_ms=host_ms,extra_allocated_bytes=peak,
                repeats=repeat)
