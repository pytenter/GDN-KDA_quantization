"""Compare against SGLang's installed batch-one KDA and the original Torch packing on GPU1."""
import argparse
from pathlib import Path

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.fla.fused_recurrent import fused_recurrent_kda_packed_decode
from kda_fast_state import CompactLayer,_hadamard
from mixed import Packed, Partitions, ValueBasis, sylvester, pack, unpack
from study import ROOT, save_json, digest

QUAL = ROOT / "run/kda_fused/qualification"

@triton.jit
def _rotate_fixture(X,Y):
    head=tl.program_id(0)
    v=tl.arange(0,128)
    x=tl.load(X+head*128+v).to(tl.float32)
    tl.store(Y+head*128+v,_hadamard(x,v))


def check_rotation(hadamard):
    mismatch=[0,0]
    for _ in range(100):
        x=torch.randn((16,128),device="cuda").bfloat16()
        for inv,mat in enumerate((hadamard,hadamard.T)):
            ref=x.float() @ mat
            out=torch.empty_like(ref)
            _rotate_fixture[(16,)](x,out,num_warps=8)
            mismatch[inv]+=int((out!=ref).sum())
    return dict(vectors_per_direction=1600,values_per_direction=204800,fp32_mismatch=mismatch)


def copy_packed(p):
    return Packed(p.high.clone(), p.codes.clone(), p.scale.clone())


def reference(p, part, basis, kw):
    h = kw["num_v_heads"]
    qkv = kw["mixed_qkv"]
    val = qkv[..., -h*128:].reshape(1,h,128)
    qkv = torch.cat((qkv[..., :-h*128],basis.encode_vector(val).to(val.dtype).flatten(-2)),dim=-1)
    physical = unpack(p, part, (h,128,128)).transpose(-1,-2).contiguous().unsqueeze(0)
    core = qkv.new_empty((1,1,h,128))
    fused_recurrent_kda_packed_decode(qkv,kw["a"].reshape(1,-1),kw["b"].reshape(1,-1),kw["A_log"].reshape(-1),
        kw["dt_bias"].reshape(-1),kw["scale"],physical,out=core,
        ssm_state_indices=torch.zeros(1,device=qkv.device,dtype=torch.int32),
        use_qk_l2norm_in_kernel=True,lower_bound=kw["lower_bound"])
    new = pack(physical[0].transpose(-1,-2),part)
    return basis.decode_vector(core).to(core.dtype), physical[0], new


def difference(x,y):
    if not x.numel(): return dict(count=0,changed=0,max_abs=0.,rel_l2=0.)
    delta=x.float()-y.float()
    return dict(count=x.numel(),changed=int((x!=y).sum()),max_abs=float(delta.abs().max()),
                rel_l2=float(delta.norm()/y.float().norm().clamp_min(1e-12)))


def run(dump_ir=None):
    from sglang.srt.batch_invariant_ops.batch_invariant_ops import enable_batch_invariant_mode
    enable_batch_invariant_mode()
    uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert uuid == "ea000002-0000-4000-8000-000000000002"
    torch.manual_seed(413)
    torch.backends.cuda.matmul.allow_tf32=False
    h=16
    dim=(h,128,128)
    state=torch.randn(dim,device="cuda")*.1
    state[0,3,:32]=0
    state[0,70,104]=9
    def rand(*shape):return torch.randn(shape,device="cuda")
    def perm():return rand(h,128).argsort(-1)
    basis_order=perm()
    bmap={"I":ValueBasis("I"),"H":ValueBasis("H",sylvester(128,"cuda")),
          "SR":ValueBasis("SR",scale=(.1+rand(h,128).abs()),order=basis_order)}
    gates=dict(mixed_qkv=rand(1,h*384).bfloat16(),a=rand(1,h*128).bfloat16(),b=rand(1,h).bfloat16(),
               A_log=rand(h),dt_bias=rand(h*128),head_v_dim=128,num_v_heads=h,scale=128**-.5,lower_bound=-5.)
    results=[]
    for name,layout,n in [("I","row_r",0),("H","row_r",0),("H","row_r",16),("H","row_g",16),
                          ("I","row_r",128),("SR","row_g",16),("SR","row_g",0)]:
        part=Partitions.make(dim,layout,perm()[:,:n],group=32 if layout=="row_g" else 128)
        basis=bmap[name]
        src=pack(state,part)
        candidate=copy_packed(src)
        layer=CompactLayer(part,basis)
        ref,rs,rp=reference(src,part,basis,gates)
        got,gs=layer.step(candidate,gates,trace=True)
        normal=copy_packed(src)
        normal_out=layer.step(normal,gates)
        repacked=pack(gs.transpose(-1,-2),part)
        pack_exact=all(torch.equal(getattr(repacked,k),getattr(candidate,k)) and
                       torch.equal(getattr(normal,k),getattr(candidate,k)) for k in vars(candidate))
        assert torch.equal(normal_out,got)
        rows={k:difference(getattr(candidate,k),getattr(rp,k)) for k in vars(candidate)}
        result=dict(basis=name,layout=layout,n=n,state=difference(gs,rs),out=difference(got,ref),pack_exact=pack_exact,**rows)
        results.append(result)
        if dump_ir and len(results)==1:
            from kda_fast_state import _decode
            from sglang.kernels.ops.attention.fla.fused_recurrent import fused_recurrent_kda_packed_decode_kernel as native
            dump_ir.mkdir(parents=True,exist_ok=True)
            for tag,kernel in (("native",native),("fused",_decode)):
                compiled=next(iter(kernel.device_caches[0][0].values()))
                for kind in ("ttgir","ptx"):
                    (dump_ir/f"{tag}.{kind}").write_text(compiled.asm[kind])
        print(name,layout,n,"out",result["out"],"state",result["state"],"pack",pack_exact,"codes",rows["codes"]["changed"],flush=True)
    rotation=check_rotation(bmap["H"].h)
    passes=rotation["fp32_mismatch"]==[0,0] and all(x["pack_exact"] and
        all(x[field]["changed"]==0 for field in ("state","out","high","codes","scale")) for x in results)
    save_json(QUAL/"fixture.json",dict(pass_gate=passes,rows=results,rotation=rotation,gpu=uuid,
        source=digest(ROOT/"kda_fast_state.py"),torch=torch.__version__))
    if not passes:raise RuntimeError("KDA fixture differs from native; see fixture.json")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--dump-ir",type=Path)
    with torch.inference_mode():run(ap.parse_args().dump_ir)
