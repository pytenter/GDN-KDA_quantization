"""Physical mode against independent dense writeback in the actual model forward."""
from pathlib import Path
from collections import defaultdict
import torch
from models import Boundary
from mixed import unpack
from plans import Method,boundary,logical_state,build
from study import ROOT,save_json


class Oracle(Boundary):
    def __init__(self,*a,axis,all_high,**kw):
        super().__init__(*a,**kw)
        self.axis,self.all_high=axis,all_high
    def write(self,i,x):
        assert x.dtype==torch.float32
        if self.all_high: x=x.half().float()
        elif self.m.kind=="gdn":
            from physical_bank import encode
            codes,scales=encode(x)
            x=codes.float()*scales
        else:
            # Frozen R128 equation in logical coordinates.
            scales=x.abs().amax(dim=-1,keepdim=True).clamp_min(1e-12)/127.
            x=(x/scales).round().clamp(-127,127).to(torch.int8).float()*scales
        self.values[i]=x[0].contiguous()
        self.writes[i]+=1


class Readouts:
    def __init__(self):self.output={}
    def state(self,*a):pass
    def norm(self,*a):pass
    def drive(self,*a):pass
    def out(self,i,x):self.output[i]=x[0,-1].float().detach()


def test_model(model,bank,doc):
    kind=model.kind
    base=ROOT/"run"/kind/"qualification";base.mkdir(exist_ok=True,parents=True)
    ids=doc["ids"][:102]
    def run(b,targets=None):
        steps={};audit={};first=None
        with b:
            cache=b.new_cache()
            for j,(pos,seq) in enumerate([(0,ids[:96])]+[(t,ids[t:t+1]) for t in range(96,len(ids))]):
                logits,cache=model.forward(seq,cache,pos)
                b.check(cache,j+1)
                state={i:logical_state(model,b,i,unpack(v,b.parts[i],model.shape) if b.storage=="packed" else v.float())
                       for i,v in b.values.items()}
                item={"logits": logits[0].detach().cpu(),"state":{},"projection":{}}
                for i in model.layers:
                    item["state"][i]=state[i].detach().cpu()
                    item["projection"][i]=b.recorder.output[i].cpu()
                if targets is None:steps[j]=item
                else:
                    ref=targets[j]; stats={}
                    for name in ("state","projection","logits"):
                        pairs=((i,item[name][i],ref[name][i]) for i in model.layers) if name!="logits" else [("head",item[name],ref[name])]
                        worst=0.
                        for i,a,z in pairs:
                            if not torch.isfinite(a).all():raise FloatingPointError((j,i,name))
                            err=float(torch.linalg.vector_norm(a.float()-z.float())/z.float().norm().clamp_min(1e-12))
                            worst=max(worst,err)
                            if first is None and err>0:first=dict(step=j,layer=i,tensor=name,relative_l2=err)
                        stats[name]=worst
                    audit[j]=stats
            example=next(iter(model.layers))
            shape=(b.values[example].memory() if b.storage=="packed" else
                   {"dense_reference":dict(shape=list(b.values[example].shape),dtype=str(b.values[example].dtype))})
            return steps,dict(steps=audit,first_nonidentical=first,example_layer=example,tensors=shape,
                    native_calls=dict(b.calls),writes=b.writes[example],next_reads=b.reads[example])
    results={}
    refs,_=run(Boundary(model,storage="fp32",recorder=Readouts()))
    _,diff=run(Boundary(model,"H",storage="fp32",recorder=Readouts()),refs)
    results["native_fp_vs_H_fp"]=diff
    # End-to-end BF16 paths may round differently. Run a separate FP64 mathematical
    # check on each actual layer's native state and measured next query.
    tf=[]
    from study import ANCHORS
    for i,row in doc["layers"].items():
        s=row["states"][96].double().cuda();q=row["q"][0].double().cuda()
        h=model.H.double()
        if kind=="gdn": restored=torch.einsum("hk,hkv->hv",q@h,h.T@s)
        else: restored=torch.einsum("hk,hkv->hv",q,s@h)@h.T
        act=torch.einsum("hk,hkv->hv",q,s)
        tf.append(float((restored-act).norm()/act.norm().clamp_min(1e-12)))
    results["fixed_state_coordinate_check_max_relative_l2"]=max(tf)
    assert max(tf)<3e-7
    del refs
    layouts=("col","row_c") if kind=="gdn" else ("row_r",)
    for n in (0,128):
        oracle=Oracle(model,"H",storage="fp32",axis=layouts[0],all_high=n==128,recorder=Readouts())
        target,_=run(oracle)
        for layout in layouts:
            m=Method("test","H",layout,n)
            _,receipt=run(boundary(model,m,bank,Readouts()),target)
            results[f"{layout}_{n}"]=receipt
            for j,d in receipt["steps"].items():
                if any(x!=0 for x in d.values()):
                    save_json(base/"first_divergence.json",receipt)
                    raise AssertionError((layout,n,j,d))
        del target
    # Match the real unquantized rotated path on its own repeat, alongside the
    # deterministic dense-vs-physical comparison above.
    results["end_to_end_fp_scope"]="Reported per-step finite-precision change after rotating the whole stack, including BF16 and MoE routing."
    save_json(base/"real_model.json",results)
    print("real pack parity",kind,"PASS",flush=True)
