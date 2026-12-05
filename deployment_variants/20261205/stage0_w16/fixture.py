"""Exercise both W16 kernels on the actual device before opening a formal request."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import torch
from mixed import Partitions, ValueBasis, pack, sylvester
from study import digest, save_json


def exact(a, b, context):
    if not torch.equal(a, b):
        raise ValueError((context, int((a != b).sum()), float((a.float()-b.float()).abs().max())))


@torch.inference_mode()
def run():
    kind, slot, target = os.environ["STAGE0_MODEL"], os.environ["STAGE0_SLOT"], Path(os.environ["STAGE0_OUT"])
    assert torch.cuda.device_count() == 1
    gpu = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    assert gpu == os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["STAGE0_UUID"]
    if kind == "gdn":
        from gdn_fast_state import LayerState as Original
        from gdn_window import GdnWindow as Production, DenseReference, EveryTokenReference
        heads, nk, layout = 32, 16, "col"
    else:
        from sglang.srt.batch_invariant_ops.batch_invariant_ops import enable_batch_invariant_mode
        enable_batch_invariant_mode()
        from kda_fast_state import CompactLayer as Original
        from kda_window import KdaWindow as Production, DenseReference, EveryTokenReference
        heads, nk, layout = 16, 16, "row_r"
    torch.manual_seed(192036)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = dict(device="cuda")
    def rand(*shape):
        return torch.randn(shape, **dev)
    H = sylvester(128, "cuda")
    shape = (heads, 128, 128)
    part = Partitions.make(shape, layout, torch.empty((heads,0),dtype=torch.long,**dev))
    validations = {}
    for basis in ("I", "H"):
        initial = rand(1, *shape) * 0.125
        initial[0,0,1,2] = 4.
        types = (Production, DenseReference, EveryTokenReference, Original)
        if kind == "gdn":
            codecs = [cls(part,basis,H) for cls in types]
            for c in codecs:
                c.prefill(initial.clone())
            states = [c.packed for c in codecs]
        else:
            codecs = [cls(part,ValueBasis(basis,H)) for cls in types]
            states = [pack(initial[0].transpose(-1,-2),part) for c in codecs]
        measurements = []
        before = [t.clone() for t in (states[0].codes, states[0].scale)]
        for j in range(1, 34):
            qkv = rand(1,(2*nk+heads)*128).bfloat16()
            a = rand(1,heads*(1 if kind=="gdn" else 128)).bfloat16()
            b, loga = rand(1,heads).bfloat16(), rand(heads)
            bias = rand(a.numel())
            kw = dict(mixed_qkv=qkv,a=a,b=b,A_log=loga,dt_bias=bias,num_v_heads=heads,
                      head_v_dim=128,scale=128**-.5,lower_bound=-5.)
            pairs = [c.decode(qkv,a,b,loga,bias,trace=True) if kind=="gdn" else c.step(state,kw,trace=True)
                     for c,state in zip(codecs,states)]
            for i,k,label in ((0,1,"w16_dense"),(2,3,"w1_frozen")):
                for n, x, y in (("out",pairs[i][0],pairs[k][0]),("state",pairs[i][1],pairs[k][1]),
                                ("codes",states[i].codes,states[k].codes),("scales",states[i].scale,states[k].scale)):
                    exact(x,y,(label,basis,j,n))
            if j%16 == 0:
                oracle_pack = pack(pairs[1][1].transpose(-1,-2),part)
                exact(oracle_pack.codes, states[0].codes, ("axis-codes",basis,j))
                exact(oracle_pack.scale, states[0].scale, ("axis-scales",basis,j))
                before = [states[0].codes.clone(), states[0].scale.clone()]
            else:
                exact(states[0].codes, before[0], ("base moved early",basis,j))
                exact(states[0].scale, before[1], ("scales moved early",basis,j))
            assert j == int(codecs[0].window.clock.item())
            if j in (1,15,16,17,31,32,33):
                measurements.append({"step": j, "base_commit": j%16==0, "match": True})
        validations[basis] = dict(steps=33, checked=measurements, packed=states[0].memory(),
                                  window=codecs[0].window.memory(), dense_oracle_in_production=False)
    path = Path(__file__).resolve().parent
    save_json(target/"fixture.json",dict(gpu=gpu,slot=slot,model=kind,passed=True,checks=validations,
              sources={n:digest(path/n) for n in ("window_kernel.py",kind+"_window.py","fixture.py")}))
    print("W1 and W16 CUDA fixtures passed",slot,flush=True)


if __name__=="__main__":
    run()
