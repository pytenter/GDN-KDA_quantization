"""Shanghai only. Exercise actual FP32 snapshot scatter and aligned2 Replay
fold over changing widths and acceptance counts; no model, no timed rows."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(os.environ['W'])/'src'))
import torch
from snap_aligned import snapshot
from coherent import spec
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import fused_mamba_state_scatter_with_mask
assert __debug__ and os.environ['P0_SITE']=='sh' and torch.cuda.device_count()==1
assert 'GPU-'+str(torch.cuda.get_device_properties(0).uuid).removeprefix('GPU-')==os.environ['P0_UUID']
torch.manual_seed(446)
def rand(*shape):return torch.randn(shape,device='cuda',dtype=torch.bfloat16)
def ints(*a):return torch.tensor(a,device='cuda',dtype=torch.int32)
one=ints(0);flush=torch.zeros(1,device='cuda',dtype=torch.int8)
s=torch.randn(1,32,128,128,device='cuda')*.01
cp=s.clone()
buf=s.new_empty(1,16,32,128,128)
d=rand(1,32,32,128); kbuf=rand(1,16,32,128)
rp=dict(d_cache=d,k_cache=kbuf,g_cache=s.new_zeros((1,32,32)),rawk_cache=torch.zeros_like(kbuf),
        rawv_cache=torch.zeros_like(d),beta_cache=s.new_zeros((1,32,32)),ssm_state_indices=one,
        cache_base=ints(0),is_flush=flush,checkpoint_state=cp,max_cache_len=32,null_block_id=-1,
        use_qk_l2norm_in_kernel=True,scale=128**-.5)
al=rand(32).float();dt=rand(32).float()
n=0
for width in list(range(2,17))+list(range(16,1,-1)):
    x=dict(q=rand(width,16,128),k=rand(width,16,128),v=rand(width,32,128),a=rand(width,32),b=rand(width,32),
           A_log=al,dt_bias=dt,query_start_loc=ints(0,width))
    out=torch.empty_like(x['v'])
    args=dict(**rp,**x,out=out,max_spec_len=width)
    for accepted in sorted({1,width//2,width}):
        buf.fill_(float('nan'));flush.zero_()
        ref=snapshot(**x,ssm_states=s,intermediate_states_buffer=buf,cache_indices=one,intermediate_state_indices=one)
        spec(**args,write_pos=ints(0))
        torch.testing.assert_close(ref,out,rtol=0,atol=0)
        assert torch.isfinite(buf[0,:width]).all() and torch.isnan(buf[0,width:]).all()
        fused_mamba_state_scatter_with_mask(s[None],buf[None],one,ints(accepted-1))
        assert torch.equal(s[0],buf[0,accepted-1])
        # Force the *next* merge, making the logical Replay state directly comparable.
        flush.fill_(1)
        spec(**args,write_pos=ints(accepted))
        torch.testing.assert_close(s,cp,rtol=0,atol=0)
        n+=1
print('DEVICE_PARITY_OK',n,flush=True)
