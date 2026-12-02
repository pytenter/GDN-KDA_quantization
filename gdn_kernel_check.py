"""CUDA checks against the original PyTorch codec, including every quantized group boundary."""
import torch
from gdn_fast_state import LayerState
from mixed import ValueBasis, Partitions, pack, unpack, sylvester
from study import save_json
from gdn_speed_fixture import DEST


def check():
    assert torch.cuda.device_count()==1 and "ea000001" in str(torch.cuda.get_device_properties(0).uuid)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(83)
    h = sylvester(128, "cuda")
    rows = []
    for layout,basis in (("col","I"),("col","H"),("row_c","H"),("row_g","SR")):
        for n in (0,16,128):
            heads, nk = 4,2
            high = torch.rand(heads,128,device="cuda").argsort(-1)[:,:n]
            part = Partitions.make((heads,128,128),layout,high,group=32 if layout=="row_g" else 128)
            sr = (torch.rand(heads,128,device="cuda")+0.5,torch.rand(heads,128,device="cuda").argsort(-1))
            bank = LayerState(part,basis,h,sr if basis=="SR" else None)
            initial = torch.randn((1,heads,128,128),device="cuda")
            bank.prefill(initial)
            worst_core = worst_state = 0.
            for step in range(5):
                before = unpack(bank.packed,part,(heads,128,128))
                a,b = torch.randn(2,heads,device="cuda",dtype=torch.bfloat16)
                log_a, bias = torch.randn(2,heads,device="cuda")
                qkv = torch.randn(1,(2*nk+heads)*128,device="cuda",dtype=torch.bfloat16)
                out,trace = bank.decode(qkv,a,b,log_a,bias,trace=True)
                q,k,v=qkv.float().reshape(-1,128).split((nk,nk,heads))
                q,k=[x*torch.rsqrt(x.square().sum(-1,keepdim=True)+1e-6) for x in (q,k)]
                if basis=="H":q,k=q@h,k@h
                if basis=="SR":v=bank.sr.encode_vector(v)
                q,k=[x.repeat_interleave(heads//nk,dim=0) for x in (q,k)]
                decay=torch.exp(-log_a.exp()*torch.nn.functional.softplus(a.float()+bias))
                beta=b.float().sigmoid().to(b.dtype).float()
                aged=before*decay[:,None,None]
                delta=(v-(aged*k[:,:,None]).sum(1))*beta[:,None]
                state=aged+k[:,:,None]*delta[:,None,:]
                core=(state*(q*128**-.5)[:,:,None]).sum(1)
                if basis=="SR":core=bank.sr.decode_vector(core)
                true_state=trace.transpose(1,2)
                torch.testing.assert_close(true_state,state,atol=1e-5,rtol=1e-5)
                torch.testing.assert_close(out.flatten(0,2).float(),core.to(out.dtype).float(),atol=.002,rtol=.008)
                expected=pack(true_state,part)
                for key in ("codes","high","scale"):
                    got,ref=getattr(bank.packed,key),getattr(expected,key)
                    if not torch.equal(got,ref):
                        raise AssertionError((layout,basis,n,step,key,(got!=ref).sum().item(),
                                              (got.float()-ref.float()).abs().max().item()))
                worst_state=max(worst_state,(true_state-state).abs().max().item())
                worst_core=max(worst_core,(out.flatten(0,2).float()-core).abs().max().item())
            rows.append(dict(layout=layout,basis=basis,n=n,steps=5,max_state_abs=worst_state,
                             max_bfloat_output_vs_float=worst_core,exact_saved_codes_fp16_scales=True))
    save_json(DEST/"kernel_cuda.json",dict(device=torch.cuda.get_device_name(),rows=rows))
    print("CUDA fixture passed",len(rows),flush=True)


if __name__=="__main__":
    check()
