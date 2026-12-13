"""Read-only feature kernels for committed Qwen GDN ReplaySSM records."""

import torch
import triton
import triton.language as tl

E1_NAMES = ("s_prev", "s_curr", "s_delta", "s_rel_delta", "s_cos",
            "residual", "scaled_residual", "rank1")
E2_NAMES = ("decay", "beta", "chunk_d", "raw_k", "rank1_proxy", "residual_proxy")
RING = ("rawk", "rawv", "g", "beta", "d")


@triton.jit
def committed_state(State, RawK, RawV, Gates, Beta, Partial,
                    slot, base, wp, count,
                    SL:tl.constexpr, SS:tl.constexpr,
                    KL:tl.constexpr, KS:tl.constexpr,
                    VL:tl.constexpr, VS:tl.constexpr,
                    GL:tl.constexpr, GS:tl.constexpr,
                    BL:tl.constexpr, BS:tl.constexpr):
    vblock = tl.program_id(0)
    head = tl.program_id(1)
    layer = tl.program_id(2)
    khead = head//2
    dk = tl.arange(0,128)
    dv = vblock*32+tl.arange(0,32)
    state_at = State+layer*SL+slot*SS+head*16384+dv[None,:]*128+dk[:,None]
    h = tl.load(state_at).to(tl.float32)
    for t in range(wp):
        ix = (base+t)&15
        key = tl.load(RawK+layer*KL+slot*KS+(khead*16+ix)*128+dk).to(tl.float32)
        value = tl.load(RawV+layer*VL+slot*VS+(head*16+ix)*128+dv).to(tl.float32)
        g = tl.load(Gates+layer*GL+slot*GS+head*16+ix).to(tl.float32)
        beta = tl.load(Beta+layer*BL+slot*BS+head*16+ix).to(tl.float32)
        key = key / tl.sqrt(tl.sum(key*key)+1e-6)
        before = h
        h *= tl.exp(g)
        residual = value-tl.sum(h*key[:,None],0)
        update = residual*beta
        h += key[:,None]*update[None,:]
        if t>=wp-count:
            delta = h-before
            pos = ((((t-wp+count)*24+layer)*32+head)*4+vblock)*7
            tl.store(Partial+pos,tl.sum(tl.sum(before*before,0),0))
            tl.store(Partial+pos+1,tl.sum(tl.sum(h*h,0),0))
            tl.store(Partial+pos+2,tl.sum(tl.sum(delta*delta,0),0))
            tl.store(Partial+pos+3,tl.sum(tl.sum(before*h,0),0))
            tl.store(Partial+pos+4,tl.sum(residual*residual))
            u2 = tl.sum(update*update)
            tl.store(Partial+pos+5,u2)
            tl.store(Partial+pos+6,u2*tl.sum(key*key))


@triton.jit
def ring_statistics(RawK, Gates, Beta, Delta, Output, slot, base, wp,
                    KL:tl.constexpr, KS:tl.constexpr, GL:tl.constexpr, GS:tl.constexpr,
                    BL:tl.constexpr, BS:tl.constexpr, DL:tl.constexpr, DS:tl.constexpr,
                    NL:tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    out_layer = tl.program_id(2)
    if NL == 4:
        layer = out_layer*7+1
    else:
        layer = out_layer
    ix = (base+wp+token)&15
    off = tl.arange(0,128)
    key = tl.load(RawK+layer*KL+slot*KS+((head//2)*16+ix)*128+off).to(tl.float32)
    d = tl.load(Delta+layer*DL+slot*DS+(head*16+ix)*128+off).to(tl.float32)
    g = tl.load(Gates+layer*GL+slot*GS+head*16+ix).to(tl.float32)
    beta = tl.load(Beta+layer*BL+slot*BS+head*16+ix).to(tl.float32)
    k2 = tl.sum(key*key)
    dn = tl.sqrt(tl.sum(d*d))
    pos = ((token*NL+out_layer)*32+head)*6
    tl.store(Output+pos,tl.exp(g))
    tl.store(Output+pos+1,beta)
    tl.store(Output+pos+2,dn)
    tl.store(Output+pos+3,tl.sqrt(k2))
    tl.store(Output+pos+4,dn*tl.sqrt(k2/(k2+1e-6)))
    tl.store(Output+pos+5,dn/tl.maximum(beta,1e-6))


def live_buffers(cache):
    raw = tuple(getattr(cache,"replayssm_"+k) for k in RING)
    state = cache.temporal
    assert state.shape[0] == 24 and state.shape[2:] == (32,128,128)
    assert state.dtype == torch.float32 and raw[0].shape[2:] == (16,16,128)
    assert raw[1].shape[2:] == (32,16,128) and raw[2].shape[2:] == (32,16)
    return state,raw


def exact(cache,slot,base,wp,n):
    assert 1 <= n <= wp <= 16
    state,(k,v,g,beta,_) = live_buffers(cache)
    data = torch.empty((n,24,32,4,7),device=state.device,dtype=torch.float32)
    committed_state[(4,32,24)](state,k,v,g,beta,data,slot,base,wp,n,
                              *state.stride()[:2],*k.stride()[:2],*v.stride()[:2],
                              *g.stride()[:2],*beta.stride()[:2],num_warps=1)
    sums = data.sum(dim=-2)
    prev,curr,delta,dot,residual,update,rank = sums.unbind(-1)
    prev = prev.sqrt()
    curr = curr.sqrt()
    delta = delta.sqrt()
    return torch.stack((prev,curr,delta,delta/(prev+1e-12),
                        dot/(prev*curr+1e-12),residual.sqrt(),update.sqrt(),rank.sqrt()),-1)


def cheap(cache,slot,base,wp,n,*,layers=24):
    state,(k,_,g,beta,d) = live_buffers(cache)
    out = torch.empty((n,layers,32,6),device=state.device,dtype=torch.float32)
    ring_statistics[(n,32,layers)](k,g,beta,d,out,slot,base,wp-n,
                                  *k.stride()[:2],*g.stride()[:2],*beta.stride()[:2],
                                  *d.stride()[:2],layers,num_warps=1)
    return out


def check_reference(cache,slot,base,wp,n,measured):
    """Independent Torch replay for first and last head groups at both ends."""
    state,(rk,rv,g,beta,_) = live_buffers(cache)
    for layer,head in ((0,0),(23,31)):
        h = state[layer,slot,head].float().clone()
        ref = []
        for t in range(wp):
            ix = (base+t)%16
            k = rk[layer,slot,head//2,ix].float()
            k = k/(k.square().sum()+1e-6).sqrt()
            decay = g[layer,slot,head,ix].exp()
            before = h
            decayed = before*decay
            r = rv[layer,slot,head,ix].float()-(decayed*k).sum(dim=-1)
            u = r*beta[layer,slot,head,ix]
            update = u[:,None]*k[None,:]
            h = decayed+update
            if t >= wp-n:
                p,c,d = before.norm(),h.norm(),(h-before).norm()
                ref.append(torch.stack((p,c,d,d/(p+1e-12),
                    ((before*h).sum())/(p*c+1e-12),r.norm(),u.norm(),update.norm())))
        torch.testing.assert_close(measured[:,layer,head],torch.stack(ref),atol=4e-5,rtol=5e-4)
