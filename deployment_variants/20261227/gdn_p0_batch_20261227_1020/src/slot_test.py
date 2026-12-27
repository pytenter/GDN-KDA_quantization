"""Independent parity check of z dispatch, negative slots, variable accepts, permuted rows, partial fold and reuse."""
import json,os,sys,hashlib
from pathlib import Path
import torch
from snap_aligned import snapshot
from coherent import spec
from align_attention import forward
import numeric
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import fused_mamba_state_scatter_with_mask as scatter
assert __debug__ and os.getenv('D_GO')=='validated' and torch.cuda.device_count()==1
assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==os.environ['MOTIVATION_GPU']
torch.manual_seed(446)
def rand(*shape):return torch.randn(*shape,device='cuda',dtype=torch.bfloat16)
def ix(v):return torch.tensor(v,device='cuda',dtype=torch.int32)
def eq(a,b):
    torch.testing.assert_close(a,b,rtol=0,atol=0)
def check(b):
 n=2*b+2
 s=torch.randn(n,32,128,128,device='cuda')*.01
 cp=s.clone()
 buf=s.new_empty(b,16,32,128,128)
 d=rand(n,32,32,128); kbuf=rand(n,16,32,128)
 pos=ix([0]*n);base=ix([29]*n);flush=ix([0]*n)
 rp=dict(d_cache=d,k_cache=kbuf,g_cache=s.new_zeros((n,32,32)),rawk_cache=torch.zeros_like(kbuf),
        rawv_cache=torch.zeros_like(d),beta_cache=s.new_zeros((n,32,32)),write_pos=pos,
        cache_base=base,is_flush=flush,checkpoint_state=cp,max_cache_len=32,null_block_id=-1,
        use_qk_l2norm_in_kernel=True,scale=128**-.5)
 al=rand(32).float();dt=rand(32).float()
 records=[]
 for w in [4,16,2,7,13,9,3,8,6,5,11,12,10,14,15,4]:
    slots=ix([2*j+1 for j in range(b)]);slots=slots.flip(0) if w%2 else slots
    rows=b*w; selected=slots.long()
    x=dict(q=rand(rows,16,128),k=rand(rows,16,128),v=rand(rows,32,128),a=rand(rows,32),b=rand(rows,32),
           A_log=al,dt_bias=dt,query_start_loc=ix(list(range(0,rows+1,w))))
    out=torch.empty_like(x['v'])
    args=dict(**rp,**x,out=out,max_spec_len=w,ssm_state_indices=slots)
    buf.fill_(float('nan'))
    ref=snapshot(**x,ssm_states=s,intermediate_states_buffer=buf,cache_indices=slots,intermediate_state_indices=ix(range(b)))
    assert torch.isfinite(buf[:,:w]).all() and torch.isnan(buf[:,w:]).all()
    flush[selected]=((pos[selected]+w>32)|(ix([(i+w)%3==0 for i in range(b)])>0)).int()
    prev=cp.clone()
    spec(**args);eq(ref,out)
    # A repeated verify must leave unused scratch and out-of-bound ring entries untouched.
    import coherent,snap_aligned
    valid=ix([2+(i*3)%(w-1) for i in range(b)])
    coherent.active_widths=snap_aligned.active_widths=valid
    guarded=torch.full_like(buf,float('nan'))
    trimmed=snapshot(**x,ssm_states=s,intermediate_states_buffer=guarded,cache_indices=slots,intermediate_state_indices=ix(range(b)))
    guard_cp=cp.clone()
    guard_rawk=rp['rawk_cache'].clone();guard_rawv=rp['rawv_cache'].clone()
    guard_g=rp['g_cache'].clone()
    alt=out.clone();names=dict(args,out=alt,checkpoint_state=guard_cp,rawk_cache=guard_rawk,rawv_cache=guard_rawv,g_cache=guard_g)
    loc=(base[selected]+pos[selected])%32
    mask=torch.arange(32,device='cuda')[None,:]
    unused=((mask-loc[:,None])%32>=valid[:,None]) & ((mask-loc[:,None])%32<w)
    # In the second invocation a flush must not fold the same entries into the checkpoint twice.
    names['is_flush']=torch.zeros_like(flush)
    names['cache_base']=base.clone();names['write_pos']=pos.clone()
    ff=selected[flush[selected].bool()]
    names['cache_base'][ff]=(base[ff]+pos[ff])%32
    names['write_pos'][ff]=0
    for r,slotno in enumerate(slots.tolist()):
        guard_g[slotno,:,unused[r]]=-314.
    spec(**names)
    eq(trimmed,alt)
    for r,cnt in enumerate(valid.tolist()):
        eq(guarded[r,:cnt],buf[r,:cnt])
        assert torch.isnan(guarded[r,cnt:]).all() and torch.all(guard_g[slots[r],:,unused[r]]==-314.)
        assert (alt.view(b,w,-1)[r,cnt:]==0).all()
    coherent.active_widths=snap_aligned.active_widths=None
    f=selected[flush[selected].bool()];eq(cp[f],s[f]);eq(cp[flush==0],prev[flush==0])
    base[f]=(base[f]+pos[f])%32;pos[f]=0
    acc=ix([[1,w,max(1,w//2)][(j+w)%3] for j in range(b)])
    scatter(s[None],buf[None],slots,acc-1)
    eq(s[selected],buf[torch.arange(b,device='cuda'),acc.long()-1])
    pos[selected]+=acc
    records.append(dict(w=w,b=b,mixed_flush=0<len(f)<b,accepted=acc.tolist()))
    if w==11:
        # A new prefilled request owns one released slot. Previous ring content is inaccessible.
        slot=selected[0]
        fresh=torch.randn_like(s[0]); cp[slot]=fresh;s[slot]=fresh;pos[slot]=0;base[slot]=0
 # Explicit invalid state slot and negative scatter index. No valid state may be overwritten.
 p=cp.clone();t=s.clone();buf.fill_(float('nan'))
 neg=slots.clone();neg[-1]=-1;flush.zero_()
 snapshot(**x,ssm_states=s,intermediate_states_buffer=buf,cache_indices=neg,intermediate_state_indices=ix(range(b)))
 assert torch.isnan(buf[-1]).all()
 scatter(s[None],buf[None],slots,ix([-1]*b));eq(t,s)
 args['ssm_state_indices']=neg;spec(**args);eq(p,cp)
 # Per-request causal boundaries and discontiguous pages, including the 32-position shard boundary.
 lengths=([31,65,32,77,130,7,254,20,89,33,18,187,65])[:b]
 total=sum(lengths)
 pages=torch.randperm(total,device='cuda').int()
 kp=rand(total,4,256);vp=rand(total,4,256);ptr=ix([sum(lengths[:j]) for j in range(b+1)])
 for ar,w in [(True,1),(False,4),(False,16)]:
    q=rand(b*w,16,256);k=rand(b*w,4,256);v=rand(b*w,4,256)
    o=torch.empty_like(q);forward(q,k,v,o,kp,vp,ptr,pages,ar)
    assert torch.isfinite(o).all()
    for j in range(b):
        r=slice(j*w,j*w+w);out=torch.empty_like(q[r])
        forward(q[r],k[r],v[r],out,kp,vp,ptr[j:j+2],pages,ar);eq(out,o[r])
 x=rand(16*b,128);weight=rand(128,128)
 eq(numeric.fixed(x,weight),torch.cat([numeric.fixed(a,weight) for a in x.split(16)]))
 return records
if __name__=='__main__':
    checks=[z for b in [1,2,4,8,13] for z in check(b)]
    assert any(t['mixed_flush'] for t in checks)
    Path(sys.argv[1]).write_text(json.dumps(dict(verified=True,checks=checks)))
    print('BATCHED_SLOT_PARITY',len(checks),flush=True)

